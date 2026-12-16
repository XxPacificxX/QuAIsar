# Security policy

## Reporting a vulnerability

Report suspected vulnerabilities in this code privately through GitHub's
[private vulnerability reporting form](https://github.com/XxPacificxX/QuAIsar/security/advisories/new).
If the form is unavailable, contact the maintainer through their GitHub profile to arrange a
private channel. Please include the affected file, the impact and the smallest input that
reproduces it.

## Responsible use

QuAIsar contains attack code: adversarial attacks on classifiers, a profiled side-channel
attack and a machine-learning attack on LWE. All of it runs against models and simulated
targets that the scripts create locally:

- Project 5 attacks simulated power traces, not hardware.
- Project 6 uses deliberately toy-sized, insecure LWE parameters. Nothing here threatens real
  ML-KEM or any deployed post-quantum scheme.
- The experiment scripts block network access while they run.

Use the code for research and education on systems you own or are authorised to test.
