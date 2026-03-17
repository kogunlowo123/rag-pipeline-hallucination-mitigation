# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it responsibly.

**Do NOT open a public GitHub issue for security vulnerabilities.**

Instead, please email: **kogunlowo@gmail.com**

Include the following in your report:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

You will receive an acknowledgment within 48 hours and a detailed response within 7 days.

## Security Best Practices

This project follows these security practices:

- API keys and credentials are managed via environment variables or secret stores
- No hardcoded credentials in source code
- Input validation via Pydantic models prevents prompt injection
- Vector store connections use TLS/SSL encryption
- PHI/PII redaction pipeline for healthcare and financial use cases
- Audit logging for all queries and generation events
- Faithfulness validation prevents hallucinated content from reaching users

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| Latest  | :white_check_mark: |

## Disclosure Policy

We follow a coordinated disclosure process. Please allow us reasonable time to address any reported vulnerabilities before public disclosure.
