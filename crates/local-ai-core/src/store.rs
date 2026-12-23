use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

pub const METRIC_COLUMNS: &[&str] = &[
    // Memory & UMA Residency (11)
    "total_mem_gb",
    "ai_mem_gb",
    "strata_mem_gb",
    "ollama_mem_gb",
    "system_mem_gb",
    "free_mem_gb",
    "gtt_used_gb",
    "vram_used_gb",
    "cached_gb",
    "swap_used_gb",
    "zfs_arc_gb",
    // Token Velocity & Inference Efficiency (7)
    "decode_tps",
    "prefill_tps",
    "strata_decode_tps",
    "ollama_decode_tps",
    "ms_per_tok",
    "mtp_accept_pct",
    "energy_tok_per_w",
    // GPU, Clocks, Power & Rails (6)
    "gpu_busy",
    "sclk_mhz",
    "power_w",
    "vddgfx_mv",
    "vddnb_mv",
    "gpu_temp",
    // CPU, Board Thermals & Cooling (8)
    "cpu_busy",
    "cpu_freq_mhz",
    "load_1m",
    "cpu_temp",
    "ram_temp",
    "nvme_temp",
    "ambient_temp",
    "fan_rpm",
    // Storage & Network Throughput (4)
    "disk_read_mb_s",
    "disk_write_mb_s",
    "net_rx_mb_s",
    "net_tx_mb_s",
    // Unsloth Studio & Local Model Repository (3)
    "unsloth_online",
    "unsloth_latency_ms",
    "local_gguf_count",
];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub ts: f64,
    // Memory & UMA Residency
    pub total_mem_gb: f64,
    pub ai_mem_gb: f64,
    pub strata_mem_gb: f64,
    pub ollama_mem_gb: f64,
    pub system_mem_gb: f64,
    pub free_mem_gb: f64,
    pub gtt_used_gb: f64,
    pub vram_used_gb: f64,
    pub cached_gb: f64,
    pub swap_used_gb: f64,
    pub zfs_arc_gb: f64,
    // Token Velocity & Inference Efficiency
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub strata_decode_tps: f64,
    pub ollama_decode_tps: f64,
    pub ms_per_tok: f64,
    pub mtp_accept_pct: f64,
    pub energy_tok_per_w: f64,
    // GPU, Clocks, Power & Rails
    pub gpu_busy: f64,
    pub sclk_mhz: f64,
    pub power_w: f64,
    pub vddgfx_mv: f64,
    pub vddnb_mv: f64,
    pub gpu_temp: f64,
    // CPU, Board Thermals & Cooling
    pub cpu_busy: f64,
    pub cpu_freq_mhz: f64,
    pub load_1m: f64,
    pub cpu_temp: f64,
    pub ram_temp: f64,
    pub nvme_temp: f64,
    pub ambient_temp: f64,
    pub fan_rpm: f64,
    // Storage & Network Throughput
    pub disk_read_mb_s: f64,
    pub disk_write_mb_s: f64,
    pub net_rx_mb_s: f64,
    pub net_tx_mb_s: f64,
    // Unsloth Studio & Local Model Repository
    pub unsloth_online: f64,
    pub unsloth_latency_ms: f64,
    pub local_gguf_count: f64,
}

impl TelemetrySample {
    fn to_values(&self) -> [f64; 39] {
        [
            self.total_mem_gb,
            self.ai_mem_gb,
            self.strata_mem_gb,
            self.ollama_mem_gb,
            self.system_mem_gb,
            self.free_mem_gb,
            self.gtt_used_gb,
            self.vram_used_gb,
            self.cached_gb,
            self.swap_used_gb,
            self.zfs_arc_gb,
            self.decode_tps,
            self.prefill_tps,
            self.strata_decode_tps,
            self.ollama_decode_tps,
            self.ms_per_tok,
            self.mtp_accept_pct,
            self.energy_tok_per_w,
            self.gpu_busy,
            self.sclk_mhz,
            self.power_w,
            self.vddgfx_mv,
            self.vddnb_mv,
            self.gpu_temp,
            self.cpu_busy,
            self.cpu_freq_mhz,
            self.load_1m,
            self.cpu_temp,
            self.ram_temp,
            self.nvme_temp,
            self.ambient_temp,
            self.fan_rpm,
            self.disk_read_mb_s,
            self.disk_write_mb_s,
            self.net_rx_mb_s,
            self.net_tx_mb_s,
            self.unsloth_online,
            self.unsloth_latency_ms,
            self.local_gguf_count,
        ]
    }

    fn from_slice(ts: f64, v: &[f64]) -> Self {
        Self {
            ts,
            total_mem_gb: v[0],
            ai_mem_gb: v[1],
            strata_mem_gb: v[2],
            ollama_mem_gb: v[3],
            system_mem_gb: v[4],
            free_mem_gb: v[5],
            gtt_used_gb: v[6],
            vram_used_gb: v[7],
            cached_gb: v[8],
            swap_used_gb: v[9],
            zfs_arc_gb: v[10],
            decode_tps: v[11],
            prefill_tps: v[12],
            strata_decode_tps: v[13],
            ollama_decode_tps: v[14],
            ms_per_tok: v[15],
            mtp_accept_pct: v[16],
            energy_tok_per_w: v[17],
            gpu_busy: v[18],
            sclk_mhz: v[19],
            power_w: v[20],
            vddgfx_mv: v[21],
            vddnb_mv: v[22],
            gpu_temp: v[23],
            cpu_busy: v[24],
            cpu_freq_mhz: v[25],
            load_1m: v[26],
            cpu_temp: v[27],
            ram_temp: v[28],
            nvme_temp: v[29],
            ambient_temp: v[30],
            fan_rpm: v[31],
            disk_read_mb_s: v[32],
            disk_write_mb_s: v[33],
            net_rx_mb_s: v[34],
            net_tx_mb_s: v[35],
            unsloth_online: v[36],
            unsloth_latency_ms: v[37],
            local_gguf_count: v[38],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryWindow {
    OneMin,
    FiveMin,
    FifteenMin,
    OneHour,
    SixHours,
    TwentyFourHours,
    Custom { start_ts: f64, end_ts: f64 },
}

impl HistoryWindow {
    pub fn bounds(self, now_ts: f64) -> (f64, f64) {
        match self {
            Self::OneMin => (now_ts - 60.0, now_ts),
            Self::FiveMin => (now_ts - 300.0, now_ts),
            Self::FifteenMin => (now_ts - 900.0, now_ts),
            Self::OneHour => (now_ts - 3_600.0, now_ts),
            Self::SixHours => (now_ts - 21_600.0, now_ts),
            Self::TwentyFourHours => (now_ts - 86_400.0, now_ts),
            Self::Custom { start_ts, end_ts } => {
                if end_ts >= start_ts {
                    (start_ts, end_ts)
                } else {
                    (end_ts, start_ts)
                }
            }
        }
    }
}

impl FromStr for HistoryWindow {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1m" | "minute" | "60s" => Ok(Self::OneMin),
            "5m" | "5min" => Ok(Self::FiveMin),
            "15m" | "15min" => Ok(Self::FifteenMin),
            "1h" | "hour" | "60m" => Ok(Self::OneHour),
            "6h" | "6hr" => Ok(Self::SixHours),
            "24h" | "day" | "1d" => Ok(Self::TwentyFourHours),
            other => Err(CoreError::InvalidWindow(format!(
                "unsupported window '{other}' (expected: 1m, 5m, 15m, 1h, 6h, 24h)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryBucket {
    pub ts: f64,
    pub sample_count: u64,
    pub avg: TelemetrySample,
    pub max: TelemetrySample,
    pub min: TelemetrySample,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkRecord {
    pub engine: String,
    pub model_id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub quant: String,
    #[serde(default)]
    pub size_gb: f64,
    #[serde(default)]
    pub context_tested: u32,
    #[serde(default)]
    pub total_tokens: u32,
    #[serde(default)]
    pub decode_tok_s: f64,
    #[serde(default)]
    pub prefill_tok_s: f64,
    #[serde(default)]
    pub ttft_ms: f64,
    #[serde(default)]
    pub elapsed_s: f64,
    #[serde(default)]
    pub draft_accept_pct: f64,
    #[serde(default)]
    pub peak_mem_gb: f64,
    #[serde(default)]
    pub avg_power_w: f64,
    #[serde(default)]
    pub tok_per_w: f64,
    #[serde(default)]
    pub joules_per_tok: f64,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub last_tested: String,
}

impl BenchmarkRecord {
    pub fn key(&self) -> String {
        format!("{}:{}", self.engine, self.model_id)
    }
}

pub struct TelemetryStore {
    conn: Connection,
    insert_raw_sql: String,
}

impl TelemetryStore {
    pub fn open(path: &Path) -> CoreResult<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        Self::from_connection(conn)
    }

    pub fn open_in_memory() -> CoreResult<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_connection(conn)
    }

    fn from_connection(conn: Connection) -> CoreResult<Self> {
        conn.execute_batch(
            "PRAGMA synchronous=NORMAL;
             PRAGMA temp_store=MEMORY;
             PRAGMA cache_size=-8000;
             PRAGMA busy_timeout=5000;",
        )?;

        let raw_cols_ddl = METRIC_COLUMNS
            .iter()
            .map(|c| format!("{c} REAL NOT NULL DEFAULT 0.0"))
            .collect::<Vec<_>>()
            .join(",\n");

        conn.execute_batch(&format!(
            "CREATE TABLE IF NOT EXISTS samples_raw (
                ts REAL PRIMARY KEY,
                {raw_cols_ddl}
            );
            CREATE INDEX IF NOT EXISTS idx_samples_raw_ts ON samples_raw(ts);"
        ))?;

        let rollup_cols_ddl = METRIC_COLUMNS
            .iter()
            .map(|c| {
                format!(
                    "avg_{c} REAL NOT NULL DEFAULT 0.0, max_{c} REAL NOT NULL DEFAULT 0.0, min_{c} REAL NOT NULL DEFAULT 0.0"
                )
            })
            .collect::<Vec<_>>()
            .join(",\n");

        conn.execute_batch(&format!(
            "CREATE TABLE IF NOT EXISTS samples_rollup_1m (
                bucket_ts INTEGER PRIMARY KEY,
                sample_count INTEGER NOT NULL DEFAULT 1,
                {rollup_cols_ddl}
            );
            CREATE INDEX IF NOT EXISTS idx_samples_rollup_1m_ts ON samples_rollup_1m(bucket_ts);"
        ))?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS benchmarks (
                key TEXT PRIMARY KEY,
                engine TEXT NOT NULL,
                model_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                last_tested TEXT NOT NULL DEFAULT ''
            );",
        )?;

        Self::ensure_columns(&conn, "samples_raw", METRIC_COLUMNS)?;
        let rollup_needed: Vec<String> = METRIC_COLUMNS
            .iter()
            .flat_map(|c| [format!("avg_{c}"), format!("max_{c}"), format!("min_{c}")])
            .collect();
        let rollup_refs: Vec<&str> = rollup_needed.iter().map(String::as_str).collect();
        Self::ensure_columns(&conn, "samples_rollup_1m", &rollup_refs)?;

        let col_names = std::iter::once("ts")
            .chain(METRIC_COLUMNS.iter().copied())
            .collect::<Vec<_>>()
            .join(", ");
        let placeholders = (0..=METRIC_COLUMNS.len())
            .map(|_| "?")
            .collect::<Vec<_>>()
            .join(", ");
        let insert_raw_sql =
            format!("INSERT OR REPLACE INTO samples_raw ({col_names}) VALUES ({placeholders})");

        Ok(Self {
            conn,
            insert_raw_sql,
        })
    }

    fn ensure_columns(conn: &Connection, table: &str, expected: &[&str]) -> CoreResult<()> {
        let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let existing: std::collections::HashSet<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<Result<_, _>>()?;
        for col in expected {
            if !existing.contains(*col) {
                conn.execute(
                    &format!("ALTER TABLE {table} ADD COLUMN {col} REAL NOT NULL DEFAULT 0.0"),
                    [],
                )?;
            }
        }
        Ok(())
    }

    pub fn journal_mode(&self) -> CoreResult<String> {
        let mode: String = self
            .conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
        Ok(mode)
    }

    pub fn quick_check(&self) -> CoreResult<bool> {
        let res: String = self
            .conn
            .query_row("PRAGMA quick_check", [], |r| r.get(0))?;
        Ok(res.eq_ignore_ascii_case("ok"))
    }

    fn sample_params(sample: &TelemetrySample) -> Vec<Value> {
        let mut vals = Vec::with_capacity(1 + METRIC_COLUMNS.len());
        vals.push(Value::Real(sample.ts));
        for v in sample.to_values() {
            vals.push(Value::Real(v));
        }
        vals
    }

    pub fn insert_sample(&mut self, sample: &TelemetrySample) -> CoreResult<()> {
        let vals = Self::sample_params(sample);
        self.conn
            .execute(&self.insert_raw_sql, params_from_iter(vals))?;
        Ok(())
    }

    pub fn insert_samples_batch(&mut self, samples: &[TelemetrySample]) -> CoreResult<usize> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(&self.insert_raw_sql)?;
            for sample in samples {
                let vals = Self::sample_params(sample);
                stmt.execute(params_from_iter(vals))?;
            }
        }
        tx.commit()?;
        Ok(samples.len())
    }

    pub fn rollup_completed_minutes(&mut self, now_ts: f64) -> CoreResult<usize> {
        let cutoff_ts = (now_ts / 60.0).floor() * 60.0;
        let target_cols = std::iter::once("bucket_ts".to_string())
            .chain(std::iter::once("sample_count".to_string()))
            .chain(
                METRIC_COLUMNS
                    .iter()
                    .flat_map(|c| [format!("avg_{c}"), format!("max_{c}"), format!("min_{c}")]),
            )
            .collect::<Vec<_>>()
            .join(", ");

        let select_exprs = METRIC_COLUMNS
            .iter()
            .flat_map(|c| [format!("AVG({c})"), format!("MAX({c})"), format!("MIN({c})")])
            .collect::<Vec<_>>()
            .join(", ");

        let sql = format!(
            "INSERT OR REPLACE INTO samples_rollup_1m ({target_cols})
             SELECT CAST(ts / 60 AS INTEGER) * 60 AS bucket_ts, COUNT(*), {select_exprs}
             FROM samples_raw
             WHERE ts < ?1
             GROUP BY bucket_ts
             ORDER BY bucket_ts ASC"
        );
        let changed = self.conn.execute(&sql, params![cutoff_ts])?;
        Ok(changed)
    }

    pub fn prune_retention(
        &mut self,
        now_ts: f64,
        raw_retention_secs: u64,
        rollup_retention_secs: u64,
    ) -> CoreResult<(usize, usize)> {
        let raw_cutoff = now_ts - raw_retention_secs as f64;
        let rollup_cutoff = (now_ts - rollup_retention_secs as f64) as i64;
        let raw_deleted = self
            .conn
            .execute("DELETE FROM samples_raw WHERE ts < ?1", params![raw_cutoff])?;
        let rollup_deleted = self.conn.execute(
            "DELETE FROM samples_rollup_1m WHERE bucket_ts < ?1",
            params![rollup_cutoff],
        )?;
        Ok((raw_deleted, rollup_deleted))
    }

    pub fn raw_sample_count(&self) -> CoreResult<u64> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM samples_raw", [], |r| r.get(0))?;
        Ok(count.max(0) as u64)
    }

    pub fn rollup_bucket_count(&self) -> CoreResult<u64> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM samples_rollup_1m", [], |r| r.get(0))?;
        Ok(count.max(0) as u64)
    }

    pub fn query_window(
        &self,
        window: HistoryWindow,
        now_ts: f64,
        max_points: usize,
    ) -> CoreResult<Vec<HistoryBucket>> {
        let (start_ts, end_ts) = window.bounds(now_ts);
        let span = (end_ts - start_ts).max(1.0);
        let points = max_points.max(1) as f64;
        let bucket_size = (span / points).max(1.0);

        let prefer_rollup = span > 21_600.0;
        if prefer_rollup {
            let rollup_count: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM samples_rollup_1m WHERE bucket_ts >= ?1 AND bucket_ts <= ?2",
                params![start_ts as i64, end_ts as i64],
                |r| r.get(0),
            )?;
            if rollup_count > 0 {
                return self.query_rollup_buckets(start_ts, end_ts, bucket_size);
            }
        }
        self.query_raw_buckets(start_ts, end_ts, bucket_size)
    }

    fn decode_bucket_row(row: &Row<'_>) -> rusqlite::Result<HistoryBucket> {
        let ts: f64 = row.get(1)?;
        let count_i: i64 = row.get(2)?;
        let n = METRIC_COLUMNS.len();
        let mut avg_v = vec![0.0; n];
        let mut max_v = vec![0.0; n];
        let mut min_v = vec![0.0; n];
        for i in 0..n {
            let base = 3 + i * 3;
            avg_v[i] = row.get(base)?;
            max_v[i] = row.get(base + 1)?;
            min_v[i] = row.get(base + 2)?;
        }
        Ok(HistoryBucket {
            ts,
            sample_count: count_i.max(0) as u64,
            avg: TelemetrySample::from_slice(ts, &avg_v),
            max: TelemetrySample::from_slice(ts, &max_v),
            min: TelemetrySample::from_slice(ts, &min_v),
        })
    }

    fn query_raw_buckets(
        &self,
        start_ts: f64,
        end_ts: f64,
        bucket_size: f64,
    ) -> CoreResult<Vec<HistoryBucket>> {
        let aggs = METRIC_COLUMNS
            .iter()
            .flat_map(|c| [format!("AVG({c})"), format!("MAX({c})"), format!("MIN({c})")])
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT CAST((ts - ?1) / ?3 AS INTEGER) AS b_idx,
                    AVG(ts),
                    COUNT(*),
                    {aggs}
             FROM samples_raw
             WHERE ts >= ?1 AND ts <= ?2
             GROUP BY b_idx
             ORDER BY b_idx ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(
            params![start_ts, end_ts, bucket_size],
            Self::decode_bucket_row,
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    fn query_rollup_buckets(
        &self,
        start_ts: f64,
        end_ts: f64,
        bucket_size: f64,
    ) -> CoreResult<Vec<HistoryBucket>> {
        let aggs = METRIC_COLUMNS
            .iter()
            .flat_map(|c| {
                [
                    format!("AVG(avg_{c})"),
                    format!("MAX(max_{c})"),
                    format!("MIN(min_{c})"),
                ]
            })
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT CAST((bucket_ts - ?1) / ?3 AS INTEGER) AS b_idx,
                    AVG(bucket_ts),
                    SUM(sample_count),
                    {aggs}
             FROM samples_rollup_1m
             WHERE bucket_ts >= ?1 AND bucket_ts <= ?2
             GROUP BY b_idx
             ORDER BY b_idx ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(
            params![start_ts as i64, end_ts as i64, bucket_size],
            Self::decode_bucket_row,
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn upsert_benchmark(&mut self, rec: &BenchmarkRecord) -> CoreResult<()> {
        let key = rec.key();
        let json = serde_json::to_string(rec)?;
        self.conn.execute(
            "INSERT OR REPLACE INTO benchmarks (key, engine, model_id, payload_json, last_tested)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![key, rec.engine, rec.model_id, json, rec.last_tested],
        )?;
        Ok(())
    }

    pub fn get_benchmark(&self, key: &str) -> CoreResult<Option<BenchmarkRecord>> {
        let payload: Option<String> = self
            .conn
            .query_row(
                "SELECT payload_json FROM benchmarks WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        match payload {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    pub fn list_benchmarks(&self) -> CoreResult<Vec<BenchmarkRecord>> {
        let mut stmt = self
            .conn
            .prepare("SELECT payload_json FROM benchmarks ORDER BY key ASC")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(serde_json::from_str(&row?)?);
        }
        Ok(out)
    }

    pub fn import_benchmarks_json(&mut self, path: &Path) -> CoreResult<usize> {
        let raw = fs::read_to_string(path)?;
        let map: BTreeMap<String, BenchmarkRecord> = serde_json::from_str(&raw)?;
        let tx = self.conn.transaction()?;
        let mut count = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO benchmarks (key, engine, model_id, payload_json, last_tested)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for (key, rec) in map {
                let json = serde_json::to_string(&rec)?;
                stmt.execute(params![key, rec.engine, rec.model_id, json, rec.last_tested])?;
                count += 1;
            }
        }
        tx.commit()?;
        Ok(count)
    }

    pub fn export_benchmarks_json(&self, path: &Path) -> CoreResult<usize> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut map: BTreeMap<String, BenchmarkRecord> = BTreeMap::new();
        for rec in self.list_benchmarks()? {
            map.insert(rec.key(), rec);
        }
        let count = map.len();
        let body = serde_json::to_string_pretty(&map)?;
        fs::write(path, body)?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(ts: f64, gpu_busy: f64, power_w: f64) -> TelemetrySample {
        TelemetrySample {
            ts,
            gpu_busy,
            power_w,
            decode_tps: if gpu_busy > 50.0 { 42.5 } else { 0.0 },
            ..Default::default()
        }
    }

    #[test]
    fn disk_store_uses_wal_and_passes_quick_check() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("telemetry.sqlite3");
        let store = TelemetryStore::open(&db_path).unwrap();
        assert_eq!(store.journal_mode().unwrap().to_ascii_lowercase(), "wal");
        assert!(store.quick_check().unwrap());
    }

    #[test]
    fn raw_insert_rollup_and_window_queries() {
        let mut store = TelemetryStore::open_in_memory().unwrap();
        // Minute 10 (600..660): 3 samples
        let batch = vec![
            sample(605.0, 20.0, 30.0),
            sample(625.0, 50.0, 60.0),
            sample(645.0, 80.0, 90.0),
            // Current minute 11 (660..720): should NOT be rolled up when now_ts = 680
            sample(665.0, 10.0, 15.0),
        ];
        assert_eq!(store.insert_samples_batch(&batch).unwrap(), 4);
        assert_eq!(store.raw_sample_count().unwrap(), 4);

        let rolled = store.rollup_completed_minutes(680.0).unwrap();
        assert_eq!(rolled, 1);
        assert_eq!(store.rollup_bucket_count().unwrap(), 1);

        let raw_1m = store
            .query_window(HistoryWindow::OneMin, 680.0, 30)
            .unwrap();
        assert!(!raw_1m.is_empty());

        let buckets_24h = store
            .query_window(HistoryWindow::TwentyFourHours, 680.0, 60)
            .unwrap();
        assert_eq!(buckets_24h.len(), 1);
        let b = &buckets_24h[0];
        assert_eq!(b.sample_count, 3);
        assert!((b.avg.gpu_busy - 50.0).abs() < 0.01);
        assert!((b.max.gpu_busy - 80.0).abs() < 0.01);
        assert!((b.min.gpu_busy - 20.0).abs() < 0.01);
        assert!((b.avg.power_w - 60.0).abs() < 0.01);
        assert!((b.max.power_w - 90.0).abs() < 0.01);
        assert!((b.min.power_w - 30.0).abs() < 0.01);

        // Window string parsing
        assert_eq!("1m".parse::<HistoryWindow>().unwrap(), HistoryWindow::OneMin);
        assert_eq!(
            "24h".parse::<HistoryWindow>().unwrap(),
            HistoryWindow::TwentyFourHours
        );
        assert!("99y".parse::<HistoryWindow>().is_err());
    }

    #[test]
    fn retention_pruning_removes_expired_rows_only() {
        let mut store = TelemetryStore::open_in_memory().unwrap();
        let now = 400.0 * 86_400.0;
        let old_raw = sample(now - 8.0 * 86_400.0, 10.0, 20.0);
        let keep_raw = sample(now - 2.0 * 86_400.0, 30.0, 40.0);
        let ancient_rollup_raw = sample(now - 370.0 * 86_400.0, 5.0, 10.0);

        store
            .insert_samples_batch(&[ancient_rollup_raw, old_raw, keep_raw])
            .unwrap();
        store.rollup_completed_minutes(now).unwrap();
        assert_eq!(store.rollup_bucket_count().unwrap(), 3);

        let (raw_del, rollup_del) = store
            .prune_retention(now, 7 * 86_400, 365 * 86_400)
            .unwrap();
        assert_eq!(raw_del, 2);
        assert_eq!(rollup_del, 1);
        assert_eq!(store.raw_sample_count().unwrap(), 1);
        assert_eq!(store.rollup_bucket_count().unwrap(), 2);
    }

    #[test]
    fn benchmarks_json_import_export_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let in_path = dir.path().join("model_benchmarks.json");
        let out_path = dir.path().join("exported.json");

        let fixture = r#"{
  "unsloth:Inkling-2-Mini": {
    "avg_power_w": 69.8,
    "context_tested": 4096,
    "decode_tok_s": 54.0,
    "display_name": "Inkling-2-Mini",
    "draft_accept_pct": 77.9,
    "elapsed_s": 13.3,
    "engine": "unsloth",
    "error": "",
    "joules_per_tok": 1.29,
    "last_tested": "2026-12-23T08:59:42-05:00",
    "model_id": "Inkling-2-Mini",
    "peak_mem_gb": 78.03,
    "prefill_tok_s": 122.3,
    "quant": "UD-Q4_K_XL",
    "size_gb": 17.49,
    "status": "PASSED",
    "tags": ["VISION", "DSPARK"],
    "tok_per_w": 0.774,
    "total_tokens": 256,
    "ttft_ms": 9017.6
  }
}"#;
        fs::write(&in_path, fixture).unwrap();

        let mut store = TelemetryStore::open_in_memory().unwrap();
        assert_eq!(store.import_benchmarks_json(&in_path).unwrap(), 1);

        let rec = store
            .get_benchmark("unsloth:Inkling-2-Mini")
            .unwrap()
            .unwrap();
        assert_eq!(rec.decode_tok_s, 54.0);
        assert_eq!(rec.tags, vec!["VISION", "DSPARK"]);
        assert_eq!(rec.status, "PASSED");

        assert_eq!(store.export_benchmarks_json(&out_path).unwrap(), 1);
        let re_parsed: BTreeMap<String, BenchmarkRecord> =
            serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).unwrap();
        assert_eq!(re_parsed.get("unsloth:Inkling-2-Mini"), Some(&rec));
    }
}
