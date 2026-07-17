# Security policy

## Reporting a vulnerability

Do not open a public issue containing an exploitable vulnerability, credential, private
dataset, or sensitive training artifact. Once this project is hosted on GitHub, use the
repository's private security-advisory form to report it.

Include the affected version, reproduction steps, expected impact, and the smallest safe
proof of concept. Do not include real user data or active credentials.

## Security boundaries

- The core mock backend performs local file reads and writes only.
- The optional TRL backend downloads and executes third-party model code and weights under
  the policies of Hugging Face libraries. Review model repositories and avoid enabling
  remote custom code unless you trust the source.
- Configuration paths are local paths. Do not run untrusted experiment configurations.
- Training data may contain sensitive information. Sanitize it before use and never commit
  private datasets or generated model artifacts.
- Dependency vulnerabilities are checked with `pip-audit` in CI.

