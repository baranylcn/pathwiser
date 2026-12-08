# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |

Pathwiser is a research preview maintained on a best-effort basis; there is no service-level agreement.

## Reporting a vulnerability

Please report security problems **privately** through GitHub: open the repository's *Security* tab and choose *Report a vulnerability*
(<https://github.com/baranylcn/pathwiser/security/advisories/new>). Do not open a public issue for a vulnerability. Include the version, what
you did, what happened and, if you can, a minimal example. You will get an answer as soon as the maintainer can, usually within a week.

## What to be aware of

- **Model bundles are pickles.** The weights of the tree and regression models are stored with `joblib`, which can execute code when it loads
  data. Load only bundles you built yourself or whose SHA-256 you trust. `Engine.pretrained()` and `pathwiser engine fetch` compare the download with the
  checksum pinned in the code (`KNOWN_BUNDLES` in `pathwiser/engine/release.py`) and unpack nothing when it differs. `Engine.load` verifies the checksum of
  every file listed in `bundle.json`, which detects a damaged or edited bundle but not a bundle that was malicious from the start.
- **Unpacking is guarded** against paths that leave the target directory, and only `https://` and `file://` URLs are downloaded.
- **Requests are untrusted text.** The engine validates their shape and size but does not filter the content of messages; do not pass model scores
  or decisions into security-sensitive logic without your own checks.
- **No secrets are stored or sent.** The code makes network requests only to download datasets (`pathwiser data fetch`), pretrained bundles and the
  sentence encoders that `sentence-transformers` fetches from the Hugging Face hub.
