# Meld's built-in implementations

The aggregates Meld knows and the group table it keeps their running values
in, written against the public interfaces in `meld/Conversion` and
`meld/Execution` and registered by name.

Nothing here is reached into. A driver calls `registerBuiltinLowering` and
`registerBuiltinExecution` and the registries answer to the names that
follow; the libraries above this directory never mention it.

That makes these replaceable: a program linking Meld can register its own
aggregate or its own kind of table and name it in a plan, and nothing here
has to change or be present. They sit outside `lib` to keep it honest —
what the two faces of a table can say to each other is only what the public
headers carry — and outside `apps` only because Meld's own tools need them
and `apps` is optional.
