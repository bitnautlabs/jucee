# Compressed cache frontier ownership

Backported from `the 2026-09-29 change`, without the rest of that change's optimization bundle.

A compressed visible-text checkpoint is reusable only when the entire stored
visible frontier matches the incoming prefix. A partially matching system
prompt cannot justify retaining compressed state after a history rewrite.

The visible key includes the emitted reply, and is saved only when the live
checkpoint exactly matches the evaluated prompt plus generated tokens.
Failed compressed generations invalidate the session and associated live keys.
Existing protocol-specific continuation handling remains in place.

Safety can cost speed: rewritten or canonicalized histories may require fresh
prefill. This does not prove that every reported looping issue is resolved.

Regression checks live in `ds4_server_test`, including rewritten prefixes,
reply/frontier ownership, failed-session invalidation and image identity.
