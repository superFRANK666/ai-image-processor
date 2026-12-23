# Desktop release signing

Use **Actions → Desktop installers → Run workflow** from a reviewed commit on
`main`. Choose `sign=windows`, `macos` (both Apple Silicon and Intel) or
`both`. Leave `intel_update` off. A signed run produces tested workflow
artifacts only. Verify the job logs, release version and SHA-256 checksums
before publishing. It never replaces an existing release automatically.

## GitHub Actions secrets

Configure these in the repository's Actions secrets. Use single-line Base64 for
binary inputs and the entire contents of the P8 key. Base64 is not encryption.
Keep all keys, passwords and exported certificates out of the repository,
workflow inputs, logs and artifacts. Only run this workflow on ephemeral hosted
runners. Protect the release branch and review changes to build scripts.

| Secret | Value |
| --- | --- |
| WINDOWS_PFX_BASE64 | Exportable publisher certificate with a code-signing private key and trusted chain in PKCS#12 format |
| WINDOWS_PFX_PASSWORD | Password protecting the PFX |
| MAC_CERTIFICATES_P12_BASE64 | One password-protected PKCS#12 archive containing both Developer ID Application and Developer ID Installer identities with their private keys |
| MAC_CERTIFICATES_PASSWORD | Password protecting the archive |
| APPLE_TEAM_ID | Team ID in the Developer ID certificate names |
| ASC_KEY_ID | App Store Connect team API key ID |
| ASC_ISSUER_ID | Team API issuer ID |
| ASC_KEY_P8_BASE64 | Corresponding App Store Connect private key |

Only the selected platform's secrets are needed. Hardware-bound keys and cloud
signing services require a provider-specific signing integration. Do not export
non-exportable private keys. A test certificate does not establish publisher
trust on another machine.

## Checks

- Inno Setup signs both Setup and Uninstall using SHA-256 and a timestamp.
  The Windows SDK and Authenticode must validate the signer before installation.
  The installed uninstaller must match the same publisher and be timestamped.
- On each Mac runner the build signs nested binaries and the native launcher,
  signs the installer package, submits it to Apple, waits for acceptance and
  staples the ticket. Both the PKG and installed app must pass Gatekeeper.
- The installed app must pass the same offline desktop, editing, library and
  real model probes used in unsigned jobs. Missing signing credentials or a
  failed validation stop the signed build before it can upload an installer.
- With `sign=none`, a full run stages an unsigned draft for a new version.
  `intel_update=true` is only for attaching a missing unsigned Intel package
  to an existing version. Never use that option for signed releases.
