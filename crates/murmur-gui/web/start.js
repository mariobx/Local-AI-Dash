import init from "./murmur-web.js";

const status = document.getElementById("status");
if (!navigator.gpu) {
  status.textContent = window.isSecureContext
    ? "This browser does not support WebGPU, which Murmur needs."
    : "Browsers only allow WebGPU over HTTPS or on localhost. Open Murmur through an SSH tunnel or an HTTPS proxy.";
} else {
  try {
    await init();
    status.remove();
  } catch (error) {
    status.textContent = `Murmur could not start: ${error}`;
  }
}
