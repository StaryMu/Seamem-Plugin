# @seamem/dsh-plugin

DeepSeek Harness (DSH) pre-step recall for SeaMem.

DSH exposes an in-process Cordis event surface. This package listens on
`agent/pre-step`, runs `seamem-run recall` for the latest user input, and
appends the returned `<seamem-memory>` block through `createUserMessage`.

Capture remains the SeaMem DSH watcher (`seamem-plugin watch --harness dsh`);
this plugin only changes when recall can reach the current model step.

The installer (`seamem-plugin install dsh --watch --apply`) installs this
package into the DSH profile and adds one managed `seamem-dsh-memory` entry to
`cordis.patch.yml`.
