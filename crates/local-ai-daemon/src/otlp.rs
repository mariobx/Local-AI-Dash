#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use local_ai_core::BackendKind;
use serde_json::{Map, Value};
use tracing::debug;

const MAX_INPUT_MESSAGES: usize = 64;
const MAX_MESSAGE_CONTENT_BYTES: usize = 32 * 1024;
const MAX_IO_VALUE_BYTES: usize = 8 * 1024;
const MAX_STREAM_CONTENT_BYTES: usize = 256 * 1024;
const MAX_STREAM_REASONING_BYTES: usize = 128 * 1024;
const MAX_NON_STREAM_BODY_BYTES: usize = 512 * 1024;
const EXPORT_TIMEOUT_SECS: u64 = 2;

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

fn next_random_u64(salt: u64) -> u64 {
    let mut hasher = RandomState::new().build_hasher();
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    hasher.write_u64(now_unix_nanos());
    hasher.write_u64(seq);
    hasher.write_u64(salt);
    let val = hasher.finish();
    if val == 0 {
        seq.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1)
    } else {
        val
    }
}

fn generate_trace_id() -> [u8; 16] {
    let hi = next_random_u64(0x517c_c1b7_2722_0a95);
    let lo = next_random_u64(0x2545_f491_4f6c_dd1d);
    let mut id = [0u8; 16];
    id[..8].copy_from_slice(&hi.to_be_bytes());
    id[8..].copy_from_slice(&lo.to_be_bytes());
    id
}

fn generate_span_id() -> [u8; 8] {
    next_random_u64(0x9e37_79b9_7f4a_7c15).to_be_bytes()
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn append_utf8_capped(buf: &mut String, piece: &str, max_bytes: usize) {
    if buf.len() >= max_bytes || piece.is_empty() {
        return;
    }
    let remaining = max_bytes - buf.len();
    if piece.len() <= remaining {
        buf.push_str(piece);
    } else {
        let mut end = remaining;
        while end > 0 && !piece.is_char_boundary(end) {
            end -= 1;
        }
        buf.push_str(&piece[..end]);
    }
}

fn content_value_to_string(value: &Value, max_bytes: usize) -> String {
    match value {
        Value::String(s) => truncate_utf8(s, max_bytes),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    if !out.is_empty() {
                        append_utf8_capped(&mut out, "\n", max_bytes);
                    }
                    append_utf8_capped(&mut out, text, max_bytes);
                } else if part.get("type").and_then(Value::as_str) == Some("image_url") {
                    if !out.is_empty() {
                        append_utf8_capped(&mut out, "\n", max_bytes);
                    }
                    append_utf8_capped(&mut out, "[image]", max_bytes);
                }
            }
            out
        }
        Value::Null => String::new(),
        other => truncate_utf8(&other.to_string(), max_bytes),
    }
}

#[derive(Debug, Clone)]
struct CapturedToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone)]
struct CapturedMessage {
    role: String,
    content: String,
    tool_call_id: Option<String>,
    tool_calls: Vec<CapturedToolCall>,
}

#[derive(Debug, Clone)]
enum SpanAttrValue {
    String(String),
    Int(i64),
    Bool(bool),
    Double(f64),
}

#[derive(Debug, Clone)]
struct SpanAttr {
    key: String,
    value: SpanAttrValue,
}

impl SpanAttr {
    fn string(key: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            value: SpanAttrValue::String(value.into()),
        }
    }

    fn int(key: impl Into<String>, value: i64) -> Self {
        Self {
            key: key.into(),
            value: SpanAttrValue::Int(value),
        }
    }

    #[allow(dead_code)]
    fn bool(key: impl Into<String>, value: bool) -> Self {
        Self {
            key: key.into(),
            value: SpanAttrValue::Bool(value),
        }
    }

    #[allow(dead_code)]
    fn double(key: impl Into<String>, value: f64) -> Self {
        Self {
            key: key.into(),
            value: SpanAttrValue::Double(value),
        }
    }
}

#[derive(Debug, Default)]
struct TokenUsage {
    prompt: Option<i64>,
    completion: Option<i64>,
    total: Option<i64>,
}

impl TokenUsage {
    fn update_from_value(&mut self, usage: &Value) {
        if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_i64) {
            self.prompt = Some(p);
        }
        if let Some(c) = usage.get("completion_tokens").and_then(Value::as_i64) {
            self.completion = Some(c);
        }
        if let Some(t) = usage.get("total_tokens").and_then(Value::as_i64) {
            self.total = Some(t);
        }
    }
}

fn extract_tool_calls_from_array(arr: &[Value]) -> Vec<CapturedToolCall> {
    let mut out = Vec::new();
    for tc in arr {
        let id = tc
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let func = tc.get("function");
        let name = func
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let arguments = func
            .and_then(|f| f.get("arguments"))
            .map(|v| match v {
                Value::String(s) => truncate_utf8(s, MAX_MESSAGE_CONTENT_BYTES),
                other => truncate_utf8(&other.to_string(), MAX_MESSAGE_CONTENT_BYTES),
            })
            .unwrap_or_default();
        out.push(CapturedToolCall {
            id,
            name,
            arguments,
        });
    }
    out
}

pub struct LlmTraceCollector {
    endpoint: String,
    project_name: String,
    client: reqwest::Client,
    span_name: &'static str,
    asked_model: String,
    target_model: String,
    backend: BackendKind,
    start_time_unix_nano: u64,
    invocation_params: Option<String>,
    input_messages: Vec<CapturedMessage>,
    input_value: String,
    output_content: String,
    output_reasoning: String,
    output_tool_calls: BTreeMap<usize, CapturedToolCall>,
    output_role: String,
    raw_non_stream_body: Vec<u8>,
    raw_non_stream_truncated: bool,
    usage: TokenUsage,
    status_code: Option<u16>,
    error_message: Option<String>,
    emitted: bool,
}

impl LlmTraceCollector {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        endpoint: String,
        project_name: String,
        client: reqwest::Client,
        path: &str,
        asked_model: &str,
        target_model: &str,
        backend: BackendKind,
        payload: &Map<String, Value>,
    ) -> Self {
        let span_name = if path == "/v1/completions" {
            "Completion"
        } else {
            "ChatCompletion"
        };

        let mut inv = Map::new();
        for key in ["temperature", "top_p", "max_tokens", "stream"] {
            if let Some(val) = payload.get(key) {
                inv.insert(key.to_string(), val.clone());
            }
        }
        let invocation_params = if inv.is_empty() {
            None
        } else {
            serde_json::to_string(&Value::Object(inv)).ok()
        };

        let mut input_messages = Vec::new();
        let mut input_value = String::new();

        if let Some(msgs) = payload.get("messages").and_then(Value::as_array) {
            let start_idx = msgs.len().saturating_sub(MAX_INPUT_MESSAGES);
            for msg in &msgs[start_idx..] {
                let role = msg
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    .to_string();
                let content = msg
                    .get("content")
                    .map(|v| content_value_to_string(v, MAX_MESSAGE_CONTENT_BYTES))
                    .unwrap_or_default();
                let tool_call_id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let tool_calls = msg
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(|arr| extract_tool_calls_from_array(arr))
                    .unwrap_or_default();
                if role == "user" && !content.is_empty() {
                    input_value = truncate_utf8(&content, MAX_IO_VALUE_BYTES);
                }
                input_messages.push(CapturedMessage {
                    role,
                    content,
                    tool_call_id,
                    tool_calls,
                });
            }
            if input_value.is_empty()
                && let Some(last) = input_messages.last()
            {
                input_value = truncate_utf8(&last.content, MAX_IO_VALUE_BYTES);
            }
        } else if let Some(prompt) = payload.get("prompt") {
            let text = content_value_to_string(prompt, MAX_MESSAGE_CONTENT_BYTES);
            input_value = truncate_utf8(&text, MAX_IO_VALUE_BYTES);
            input_messages.push(CapturedMessage {
                role: "user".to_string(),
                content: text,
                tool_call_id: None,
                tool_calls: Vec::new(),
            });
        }

        Self {
            endpoint,
            project_name,
            client,
            span_name,
            asked_model: asked_model.to_string(),
            target_model: target_model.to_string(),
            backend,
            start_time_unix_nano: now_unix_nanos(),
            invocation_params,
            input_messages,
            input_value,
            output_content: String::new(),
            output_reasoning: String::new(),
            output_tool_calls: BTreeMap::new(),
            output_role: "assistant".to_string(),
            raw_non_stream_body: Vec::new(),
            raw_non_stream_truncated: false,
            usage: TokenUsage::default(),
            status_code: None,
            error_message: None,
            emitted: false,
        }
    }

    pub fn set_status(&mut self, status_code: u16) {
        self.status_code = Some(status_code);
    }

    pub fn record_error(&mut self, status_code: Option<u16>, message: impl Into<String>) {
        if let Some(code) = status_code {
            self.status_code = Some(code);
        }
        self.error_message = Some(truncate_utf8(&message.into(), MAX_IO_VALUE_BYTES));
    }

    pub fn record_sse_json(&mut self, json: &Value) {
        if let Some(usage) = json.get("usage")
            && usage.is_object()
        {
            self.usage.update_from_value(usage);
        }
        let Some(choice) = json
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        else {
            return;
        };

        if let Some(delta) = choice.get("delta") {
            if let Some(role) = delta.get("role").and_then(Value::as_str)
                && !role.is_empty()
            {
                self.output_role = role.to_string();
            }
            if let Some(content) = delta.get("content").and_then(Value::as_str) {
                append_utf8_capped(&mut self.output_content, content, MAX_STREAM_CONTENT_BYTES);
            }
            if let Some(rc) = delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .or_else(|| delta.get("reasoning").and_then(Value::as_str))
            {
                append_utf8_capped(
                    &mut self.output_reasoning,
                    rc,
                    MAX_STREAM_REASONING_BYTES,
                );
            }
            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for (pos, tc) in tool_calls.iter().enumerate() {
                    let idx = tc
                        .get("index")
                        .and_then(Value::as_u64)
                        .map(|i| i as usize)
                        .unwrap_or(pos);
                    let entry = self
                        .output_tool_calls
                        .entry(idx)
                        .or_insert_with(|| CapturedToolCall {
                            id: String::new(),
                            name: String::new(),
                            arguments: String::new(),
                        });
                    if let Some(id) = tc.get("id").and_then(Value::as_str)
                        && !id.is_empty()
                    {
                        entry.id = id.to_string();
                    }
                    if let Some(func) = tc.get("function") {
                        if let Some(name) = func.get("name").and_then(Value::as_str)
                            && !name.is_empty()
                        {
                            entry.name.push_str(name);
                        }
                        if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                            append_utf8_capped(
                                &mut entry.arguments,
                                args,
                                MAX_MESSAGE_CONTENT_BYTES,
                            );
                        }
                    }
                }
            }
        } else if let Some(text) = choice.get("text").and_then(Value::as_str) {
            append_utf8_capped(&mut self.output_content, text, MAX_STREAM_CONTENT_BYTES);
        }
    }

    pub fn record_non_stream_chunk(&mut self, chunk: &[u8]) {
        if self.raw_non_stream_truncated {
            return;
        }
        let remaining = MAX_NON_STREAM_BODY_BYTES.saturating_sub(self.raw_non_stream_body.len());
        if chunk.len() <= remaining {
            self.raw_non_stream_body.extend_from_slice(chunk);
        } else {
            self.raw_non_stream_body
                .extend_from_slice(&chunk[..remaining]);
            self.raw_non_stream_truncated = true;
        }
    }

    fn finalize_non_stream_body(&mut self) {
        if self.raw_non_stream_body.is_empty() || self.raw_non_stream_truncated {
            return;
        }
        let Ok(json) = serde_json::from_slice::<Value>(&self.raw_non_stream_body) else {
            return;
        };
        if let Some(usage) = json.get("usage")
            && usage.is_object()
        {
            self.usage.update_from_value(usage);
        }
        let Some(choice) = json
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        else {
            if let Some(err_msg) = json
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
            {
                self.error_message = Some(truncate_utf8(err_msg, MAX_IO_VALUE_BYTES));
            }
            return;
        };

        if let Some(msg) = choice.get("message") {
            if let Some(role) = msg.get("role").and_then(Value::as_str)
                && !role.is_empty()
            {
                self.output_role = role.to_string();
            }
            if let Some(content) = msg.get("content") {
                let text = content_value_to_string(content, MAX_STREAM_CONTENT_BYTES);
                if !text.is_empty() {
                    self.output_content = text;
                }
            }
            if let Some(rc) = msg
                .get("reasoning_content")
                .and_then(Value::as_str)
                .or_else(|| msg.get("reasoning").and_then(Value::as_str))
            {
                self.output_reasoning = truncate_utf8(rc, MAX_STREAM_REASONING_BYTES);
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for (idx, tc) in extract_tool_calls_from_array(tcs).into_iter().enumerate() {
                    self.output_tool_calls.insert(idx, tc);
                }
            }
        } else if let Some(text) = choice.get("text").and_then(Value::as_str) {
            self.output_content = truncate_utf8(text, MAX_STREAM_CONTENT_BYTES);
        }
    }

    fn build_attributes(&self) -> Vec<SpanAttr> {
        let mut attrs = vec![
            SpanAttr::string("openinference.span.kind", "LLM"),
            SpanAttr::string("llm.model_name", self.target_model.clone()),
            SpanAttr::string("llm.provider", self.backend.to_string()),
            SpanAttr::string("local_ai.asked_model", self.asked_model.clone()),
            SpanAttr::string("local_ai.backend", self.backend.to_string()),
        ];

        if let Some(code) = self.status_code {
            attrs.push(SpanAttr::int("http.status_code", i64::from(code)));
        }
        if let Some(ref params) = self.invocation_params {
            attrs.push(SpanAttr::string("llm.invocation_parameters", params.clone()));
        }
        if !self.input_value.is_empty() {
            attrs.push(SpanAttr::string("input.value", self.input_value.clone()));
        }

        let output_value = if !self.output_content.is_empty() {
            truncate_utf8(&self.output_content, MAX_IO_VALUE_BYTES)
        } else if !self.output_tool_calls.is_empty() {
            let summary: Vec<String> = self
                .output_tool_calls
                .values()
                .map(|tc| format!("{}({})", tc.name, tc.arguments))
                .collect();
            truncate_utf8(&summary.join("\n"), MAX_IO_VALUE_BYTES)
        } else if !self.output_reasoning.is_empty() {
            truncate_utf8(&self.output_reasoning, MAX_IO_VALUE_BYTES)
        } else {
            String::new()
        };
        if !output_value.is_empty() {
            attrs.push(SpanAttr::string("output.value", output_value));
        }

        for (i, msg) in self.input_messages.iter().enumerate() {
            attrs.push(SpanAttr::string(
                format!("llm.input_messages.{i}.message.role"),
                msg.role.clone(),
            ));
            if !msg.content.is_empty() {
                attrs.push(SpanAttr::string(
                    format!("llm.input_messages.{i}.message.content"),
                    msg.content.clone(),
                ));
            }
            if let Some(ref tcid) = msg.tool_call_id {
                attrs.push(SpanAttr::string(
                    format!("llm.input_messages.{i}.message.tool_call_id"),
                    tcid.clone(),
                ));
            }
            for (j, tc) in msg.tool_calls.iter().enumerate() {
                if !tc.id.is_empty() {
                    attrs.push(SpanAttr::string(
                        format!("llm.input_messages.{i}.message.tool_calls.{j}.tool_call.id"),
                        tc.id.clone(),
                    ));
                }
                if !tc.name.is_empty() {
                    attrs.push(SpanAttr::string(
                        format!(
                            "llm.input_messages.{i}.message.tool_calls.{j}.tool_call.function.name"
                        ),
                        tc.name.clone(),
                    ));
                }
                if !tc.arguments.is_empty() {
                    attrs.push(SpanAttr::string(
                        format!(
                            "llm.input_messages.{i}.message.tool_calls.{j}.tool_call.function.arguments"
                        ),
                        tc.arguments.clone(),
                    ));
                }
            }
        }

        if !self.output_content.is_empty() || !self.output_tool_calls.is_empty() {
            attrs.push(SpanAttr::string(
                "llm.output_messages.0.message.role",
                self.output_role.clone(),
            ));
            if !self.output_content.is_empty() {
                attrs.push(SpanAttr::string(
                    "llm.output_messages.0.message.content",
                    truncate_utf8(&self.output_content, MAX_MESSAGE_CONTENT_BYTES),
                ));
            }
            for (j, tc) in self.output_tool_calls.values().enumerate() {
                if !tc.id.is_empty() {
                    attrs.push(SpanAttr::string(
                        format!("llm.output_messages.0.message.tool_calls.{j}.tool_call.id"),
                        tc.id.clone(),
                    ));
                }
                if !tc.name.is_empty() {
                    attrs.push(SpanAttr::string(
                        format!(
                            "llm.output_messages.0.message.tool_calls.{j}.tool_call.function.name"
                        ),
                        tc.name.clone(),
                    ));
                }
                if !tc.arguments.is_empty() {
                    attrs.push(SpanAttr::string(
                        format!(
                            "llm.output_messages.0.message.tool_calls.{j}.tool_call.function.arguments"
                        ),
                        tc.arguments.clone(),
                    ));
                }
            }
        }

        if !self.output_reasoning.is_empty() {
            attrs.push(SpanAttr::string(
                "local_ai.reasoning_content",
                truncate_utf8(&self.output_reasoning, MAX_MESSAGE_CONTENT_BYTES),
            ));
        }

        if let Some(p) = self.usage.prompt {
            attrs.push(SpanAttr::int("llm.token_count.prompt", p));
        }
        if let Some(c) = self.usage.completion {
            attrs.push(SpanAttr::int("llm.token_count.completion", c));
        }
        if let Some(t) = self.usage.total {
            attrs.push(SpanAttr::int("llm.token_count.total", t));
        } else if let (Some(p), Some(c)) = (self.usage.prompt, self.usage.completion) {
            attrs.push(SpanAttr::int("llm.token_count.total", p.saturating_add(c)));
        }

        attrs
    }

    pub fn finish(&mut self) {
        if self.emitted {
            return;
        }
        self.emitted = true;
        self.finalize_non_stream_body();

        let end_time_unix_nano = now_unix_nanos().max(self.start_time_unix_nano);
        let is_error = self.error_message.is_some()
            || self.status_code.is_some_and(|code| code >= 400);
        let status_code_proto = if is_error { 2 } else { 1 };
        let status_msg = self.error_message.as_deref().unwrap_or("");

        let attrs = self.build_attributes();
        let body = encode_export_trace_request(
            &self.project_name,
            self.span_name,
            generate_trace_id(),
            generate_span_id(),
            self.start_time_unix_nano,
            end_time_unix_nano,
            &attrs,
            status_code_proto,
            status_msg,
        );

        let endpoint = self.endpoint.clone();
        let project = self.project_name.clone();
        let client = self.client.clone();

        tokio::spawn(async move {
            let res = client
                .post(&endpoint)
                .header("content-type", "application/x-protobuf")
                .header("x-project-name", &project)
                .timeout(Duration::from_secs(EXPORT_TIMEOUT_SECS))
                .body(body)
                .send()
                .await;
            match res {
                Ok(resp) if !resp.status().is_success() => {
                    debug!(
                        endpoint = %endpoint,
                        status = %resp.status(),
                        "OTLP trace export rejected"
                    );
                }
                Err(err) => {
                    debug!(
                        endpoint = %endpoint,
                        error = %err.without_url(),
                        "OTLP trace export failed"
                    );
                }
                Ok(_) => {}
            }
        });
    }
}

impl Drop for LlmTraceCollector {
    fn drop(&mut self) {
        if !self.emitted {
            self.finish();
        }
    }
}

// --- Zero-dependency standard Protobuf wire encoder for OTLP traces ---

fn encode_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn encode_tag(out: &mut Vec<u8>, field_number: u32, wire_type: u8) {
    encode_varint(out, ((field_number as u64) << 3) | u64::from(wire_type));
}

fn encode_len_delimited(out: &mut Vec<u8>, field_number: u32, bytes: &[u8]) {
    encode_tag(out, field_number, 2);
    encode_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn encode_string(out: &mut Vec<u8>, field_number: u32, s: &str) {
    encode_len_delimited(out, field_number, s.as_bytes());
}

fn encode_varint_field(out: &mut Vec<u8>, field_number: u32, value: u64) {
    encode_tag(out, field_number, 0);
    encode_varint(out, value);
}

fn encode_fixed64_field(out: &mut Vec<u8>, field_number: u32, value: u64) {
    encode_tag(out, field_number, 1);
    out.extend_from_slice(&value.to_le_bytes());
}

fn encode_key_value(out: &mut Vec<u8>, attr: &SpanAttr) {
    let mut kv = Vec::new();
    encode_string(&mut kv, 1, &attr.key);

    let mut any_val = Vec::new();
    match &attr.value {
        SpanAttrValue::String(s) => encode_string(&mut any_val, 1, s),
        SpanAttrValue::Bool(b) => encode_varint_field(&mut any_val, 2, u64::from(*b)),
        SpanAttrValue::Int(i) => encode_varint_field(&mut any_val, 3, *i as u64),
        SpanAttrValue::Double(d) => encode_fixed64_field(&mut any_val, 4, d.to_bits()),
    }
    encode_len_delimited(&mut kv, 2, &any_val);

    encode_len_delimited(out, 1, &kv);
}

fn encode_span_attribute(out: &mut Vec<u8>, field_number: u32, attr: &SpanAttr) {
    let mut kv = Vec::new();
    encode_string(&mut kv, 1, &attr.key);

    let mut any_val = Vec::new();
    match &attr.value {
        SpanAttrValue::String(s) => encode_string(&mut any_val, 1, s),
        SpanAttrValue::Bool(b) => encode_varint_field(&mut any_val, 2, u64::from(*b)),
        SpanAttrValue::Int(i) => encode_varint_field(&mut any_val, 3, *i as u64),
        SpanAttrValue::Double(d) => encode_fixed64_field(&mut any_val, 4, d.to_bits()),
    }
    encode_len_delimited(&mut kv, 2, &any_val);

    encode_len_delimited(out, field_number, &kv);
}

#[allow(clippy::too_many_arguments)]
fn encode_export_trace_request(
    project_name: &str,
    span_name: &str,
    trace_id: [u8; 16],
    span_id: [u8; 8],
    start_time_unix_nano: u64,
    end_time_unix_nano: u64,
    attrs: &[SpanAttr],
    status_code: u64,
    status_message: &str,
) -> Vec<u8> {
    let mut resource = Vec::new();
    encode_key_value(&mut resource, &SpanAttr::string("service.name", "local-ai-daemon"));
    encode_key_value(
        &mut resource,
        &SpanAttr::string("openinference.project.name", project_name),
    );

    let mut scope = Vec::new();
    encode_string(&mut scope, 1, "local-ai-daemon");
    encode_string(&mut scope, 2, env!("CARGO_PKG_VERSION"));

    let mut status = Vec::new();
    if !status_message.is_empty() {
        encode_string(&mut status, 2, status_message);
    }
    encode_varint_field(&mut status, 3, status_code);

    let mut span = Vec::new();
    encode_len_delimited(&mut span, 1, &trace_id);
    encode_len_delimited(&mut span, 2, &span_id);
    encode_string(&mut span, 5, span_name);
    encode_varint_field(&mut span, 6, 1); // SPAN_KIND_INTERNAL
    encode_fixed64_field(&mut span, 7, start_time_unix_nano);
    encode_fixed64_field(&mut span, 8, end_time_unix_nano);
    for attr in attrs {
        encode_span_attribute(&mut span, 9, attr);
    }
    encode_len_delimited(&mut span, 15, &status);

    let mut scope_spans = Vec::new();
    encode_len_delimited(&mut scope_spans, 1, &scope);
    encode_len_delimited(&mut scope_spans, 2, &span);

    let mut resource_spans = Vec::new();
    encode_len_delimited(&mut resource_spans, 1, &resource);
    encode_len_delimited(&mut resource_spans, 2, &scope_spans);

    let mut request = Vec::new();
    encode_len_delimited(&mut request, 1, &resource_spans);
    request
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_varint(buf: &[u8], pos: &mut usize) -> u64 {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = buf[*pos];
            *pos += 1;
            result |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return result;
            }
            shift += 7;
        }
    }

    fn read_fields(buf: &[u8]) -> Vec<(u32, u8, Vec<u8>)> {
        let mut pos = 0;
        let mut fields = Vec::new();
        while pos < buf.len() {
            let tag = decode_varint(buf, &mut pos);
            let field_num = (tag >> 3) as u32;
            let wire_type = (tag & 0x7) as u8;
            let data = match wire_type {
                0 => {
                    let v = decode_varint(buf, &mut pos);
                    v.to_le_bytes().to_vec()
                }
                1 => {
                    let slice = buf[pos..pos + 8].to_vec();
                    pos += 8;
                    slice
                }
                2 => {
                    let len = decode_varint(buf, &mut pos) as usize;
                    let slice = buf[pos..pos + len].to_vec();
                    pos += len;
                    slice
                }
                other => panic!("unexpected wire type {other}"),
            };
            fields.push((field_num, wire_type, data));
        }
        fields
    }

    #[test]
    fn protobuf_wire_encoding_matches_otlp_schema() {
        let trace_id = [1u8; 16];
        let span_id = [2u8; 8];
        let attrs = vec![
            SpanAttr::string("openinference.span.kind", "LLM"),
            SpanAttr::int("llm.token_count.prompt", 12),
            SpanAttr::bool("custom.flag", true),
            SpanAttr::double("custom.score", 0.75),
        ];

        let encoded = encode_export_trace_request(
            "local-ai-dash",
            "ChatCompletion",
            trace_id,
            span_id,
            1_700_000_000_000_000_000,
            1_700_000_001_000_000_000,
            &attrs,
            1,
            "",
        );

        let root = read_fields(&encoded);
        assert_eq!(root.len(), 1);
        assert_eq!(root[0].0, 1); // resource_spans

        let rs = read_fields(&root[0].2);
        assert_eq!(rs[0].0, 1); // resource
        assert_eq!(rs[1].0, 2); // scope_spans

        let ss = read_fields(&rs[1].2);
        assert_eq!(ss[0].0, 1); // scope
        assert_eq!(ss[1].0, 2); // span

        let span = read_fields(&ss[1].2);
        assert_eq!(span[0], (1, 2, trace_id.to_vec()));
        assert_eq!(span[1], (2, 2, span_id.to_vec()));
        assert_eq!(span[2], (5, 2, b"ChatCompletion".to_vec()));
        assert_eq!(span[3].0, 6); // kind
        assert_eq!(span[3].1, 0);
        assert_eq!(u64::from_le_bytes(span[3].2[..8].try_into().unwrap()), 1);
        assert_eq!(span[4].0, 7); // start_time_unix_nano
        assert_eq!(span[4].1, 1);
        assert_eq!(
            u64::from_le_bytes(span[4].2[..8].try_into().unwrap()),
            1_700_000_000_000_000_000
        );
        assert_eq!(span[5].0, 8); // end_time_unix_nano
        assert_eq!(span[5].1, 1);
        assert_eq!(
            u64::from_le_bytes(span[5].2[..8].try_into().unwrap()),
            1_700_000_001_000_000_000
        );

        let attr_fields: Vec<_> = span.iter().filter(|(f, _, _)| *f == 9).collect();
        assert_eq!(attr_fields.len(), 4);

        let first_kv = read_fields(&attr_fields[0].2);
        assert_eq!(first_kv[0], (1, 2, b"openinference.span.kind".to_vec()));
        let first_val = read_fields(&first_kv[1].2);
        assert_eq!(first_val[0], (1, 2, b"LLM".to_vec()));

        let status_field = span.iter().find(|(f, _, _)| *f == 15).unwrap();
        let status = read_fields(&status_field.2);
        assert_eq!(status[0].0, 3); // StatusCode OK = 1
        assert_eq!(u64::from_le_bytes(status[0].2[..8].try_into().unwrap()), 1);
    }

    #[test]
    fn collector_assembles_sse_deltas_tool_calls_and_usage() {
        let payload = serde_json::json!({
            "model": "gemma-4-12B-agentic-v2",
            "temperature": 0.2,
            "stream": true,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Check status"}
            ]
        });
        let mut collector = LlmTraceCollector::new(
            "http://127.0.0.1:6006/v1/traces".to_string(),
            "local-ai-dash".to_string(),
            reqwest::Client::new(),
            "/v1/chat/completions",
            "gemma-4-12B-agentic-v2",
            "gemma-4-12B-agentic-v2",
            BackendKind::LlamaServer,
            payload.as_object().unwrap(),
        );
        collector.set_status(200);
        collector.record_sse_json(&serde_json::json!({
            "choices": [{
                "delta": {
                    "role": "assistant",
                    "reasoning_content": "Let me ",
                    "content": "Done: "
                }
            }]
        }));
        collector.record_sse_json(&serde_json::json!({
            "choices": [{
                "delta": {
                    "content": "ok",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "run_cmd", "arguments": "{\"cmd\":"}
                    }]
                }
            }]
        }));
        collector.record_sse_json(&serde_json::json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": "\"ls\"}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        }));

        let attrs = collector.build_attributes();
        let find = |k: &str| {
            attrs
                .iter()
                .find(|a| a.key == k)
                .map(|a| &a.value)
        };
        assert!(matches!(find("output.value"), Some(SpanAttrValue::String(s)) if s == "Done: ok"));
        assert!(matches!(
            find("local_ai.reasoning_content"),
            Some(SpanAttrValue::String(s)) if s == "Let me "
        ));
        assert!(matches!(
            find("llm.output_messages.0.message.tool_calls.0.tool_call.id"),
            Some(SpanAttrValue::String(s)) if s == "call_1"
        ));
        assert!(matches!(
            find("llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"),
            Some(SpanAttrValue::String(s)) if s == "{\"cmd\":\"ls\"}"
        ));
        assert!(matches!(find("llm.token_count.total"), Some(SpanAttrValue::Int(15))));
        collector.emitted = true; // prevent Drop spawn in unit test
    }

    #[test]
    fn collector_extracts_non_stream_response_and_truncates_utf8() {
        let payload = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let mut collector = LlmTraceCollector::new(
            "http://127.0.0.1:6006/v1/traces".to_string(),
            "local-ai-dash".to_string(),
            reqwest::Client::new(),
            "/v1/chat/completions",
            "test-model",
            "test-model",
            BackendKind::Ollama,
            payload.as_object().unwrap(),
        );
        collector.set_status(200);
        let body = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "WORKERS_LIVE_OK",
                    "reasoning": "straight answer"
                }
            }],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}
        });
        collector.record_non_stream_chunk(body.to_string().as_bytes());
        collector.finalize_non_stream_body();
        let attrs = collector.build_attributes();
        assert!(attrs.iter().any(|a| a.key == "output.value" && matches!(&a.value, SpanAttrValue::String(s) if s == "WORKERS_LIVE_OK")));
        assert!(attrs.iter().any(|a| a.key == "llm.token_count.total" && matches!(&a.value, SpanAttrValue::Int(10))));

        let truncated = truncate_utf8("héllo 🚀 world", 8);
        assert!(truncated.len() <= 8);
        assert!(std::str::from_utf8(truncated.as_bytes()).is_ok());
        collector.emitted = true; // prevent Drop spawn in unit test
    }
}
