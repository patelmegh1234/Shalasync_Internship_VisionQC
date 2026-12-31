# Security Policy & Production Hardening Controls

## Supported Versions & Security Baseline

All three capstone services (`AcousticSpace`, `RiskShield`, `VisionQC`) implement defense-in-depth engineering controls:

1. **Input & Payload Guards**:
   - Strict binary magic-byte container validation (`RIFF/WAVE`, `ID3/MP3`, `fLaC`, `OggS` for audio; `PNG`, `JPEG`, `BMP`, `WEBP` for vision) independent of file extensions.
   - Enforced payload size ceilings (25 MB audio, 10 MB image), duration ceilings (`<= 120s`), and image resolution ceilings (`<= 4096x4096`).
   - Filename sanitization preventing path traversal (`..`, slashes, control characters).
2. **API & Transport Hardening**:
   - Security headers middleware (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Cache-Control: no-store`, `X-Request-ID`).
   - Constant-time `hmac.compare_digest` API key validation (`X-API-Key`) when enabled.
   - Token-bucket rate limiting via `slowapi` and strict CORS origin allowlisting.
3. **Container & Supply-Chain Security**:
   - Non-root execution (`appuser`) inside minimal Python slim and Alpine Nginx containers.
   - Zero hardcoded credentials; `.env` excluded via `.gitignore`.
   - Automated CI SAST (`bandit`), lint (`ruff`), and secret scanning (`gitleaks`).

## Reporting a Vulnerability

Please report security issues privately to the repository maintainer or `security@shalasync.in` rather than opening a public issue.
