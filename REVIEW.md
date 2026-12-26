# Reviewing hud-python

Review adversarially: assume the change breaks something and find where. `AGENTS.md`
holds the rules a change must meet (Contracts, Principles, Code); a change that breaks
one is a finding. This guide is how to look.

## Behavior

- Trace each changed contract from a real producer to a real consumer. Ask who
  calls the code, with what inputs, and what they do with its output.
- Look for inputs a real producer emits that the change mishandles, and for
  outputs the change emits that a real consumer cannot read.
- Find the cause. A fix that retries, widens a timeout, suppresses a check, or
  special-cases the reported input treats a symptom; the finding is where the
  fault is.
- Check every place the same rule applies. A fix for one instance that leaves its
  siblings broken is a finding.
- Name the consumers of anything public. Environments and services pin `hud` to a
  release range, so a changed signature, return type, or default inside that range
  breaks them. Compatibility kept for a consumer nobody can name is also a finding.
- When you find a break, give the input or sequence that triggers it.

## Design

CI fails a change that names something against PEP 8, passes a boolean by position,
hides an error, reaches into a private name, or adds an internal interface with one
implementation. Nothing automatic catches the rest, so look for it. Each of these is a
finding:

- A second name for an idea that already has one, or a name that nothing needs. A new
  idea can have a new name. The CI run's summary lists the names a change adds to and
  removes from `hud/`.
- Required data read with `.get(key, default)`, a `hasattr` probe on a HUD type, or
  an unknown key dropped. Input is parsed once, at the edge, into a model that refuses
  what it does not know.
- A check, cast, default, conversion or set-up step that makes up for a loose type. Ask
  who can make the value go wrong. If only `hud`'s own code can, the finding is the type
  or signature that allows it, not the line. A value from a file, the network, a user's
  own code or an older release is checked once, where it enters.
- A string two modules have to agree on, such as a span or tool name, written out in
  both. They import one `Literal`, `StrEnum` or constant.
- An `if`/`elif` chain on strings where a `match` or a table of handlers would do, or
  nesting past three levels where an early return would.
- More than two positional parameters. The rest are keyword-only.
- A returned tuple that callers unpack by position. A `NamedTuple` or a frozen
  dataclass names each part.
- A sleep in a loop, waiting for something the code could await.
- A mutable field on an object that several holders share.
- A class with one method and no state, or per-run state kept on an agent or provider.
- A base class with one subclass, or one whose subclasses sit in other layers. An
  interface is a `Protocol`, and implementations match it without inheriting. `Task` is
  the exception, because a format's row inherits its fields.
- An import from a lower layer to a higher one, a lazy import included.
- A component that builds or imports the provider, HTTP client, sandbox or sink it
  uses. It takes one as a parameter typed by its interface, and the entry point that
  owns the default builds it.
- A client, cache or parsed file held at module level. State lives in an object the
  caller holds and closes.
- An input found missing halfway through a run. The signature declares it, and the
  caller refuses before anything starts.
- A built-in that relies on something a user's own implementation cannot reach.
- A type or an abbreviation in a name.

## Size and completeness

- Ask whether a much smaller change would do the same. A component, flag, or layer
  that nothing needs today is a finding, and so is a diff that grew in every
  review round without its design being revisited.
- A change finishes what it starts. Code it made dead, and a caveat or follow-up
  left where the fix should be, are findings.

## Proof

- "Fixed" rests on the real path having run: a test through the public boundary
  that fails with the fix reverted, or the lane that exercises the change. A
  passing build or type check is not proof.
- A declared dependency range is one CI exercises. A floor below the version the
  code needs is a finding.

## Tests

The rules are under "No fake tests" in `AGENTS.md`. Treat each of these as a finding:

- A test that patches a `hud` name, reads a private attribute, or asserts that a
  fake was called the way it was set up.
- A test that asserts prompt text, rendered output or argv.
- A test that only re-checks the author's change, or that would pass with the
  code under test deleted.
- A regression test that would still pass with its fix reverted.

## Prose

CI refuses comments and long docstrings in `hud` and `tests`. What it cannot see is a
comment that moved: a name as long as a sentence, a docstring that explains the
implementation, or a constant that exists to carry a remark is a finding. The reason
belongs in a type, a test or the commit message.

Docs, commit messages and PR descriptions say what is and what the reader needs.
History, measured counts, and the reasoning behind a version choice belong in the
commit message alone.

## Isolation and credentials

For changes to `hud/environment`, the runtimes, egress, or Harbor, ask what an
agent inside the sandbox could now do: read the host's credentials, reach the
control channel, run code outside the sandbox, or keep a process alive past
teardown. Anything it newly could is a finding.

## Responding to review

Review comments, a bot's included, are evidence. Verify each against the code,
fix what the change introduced at its root, and answer the rest with the reason.
When a second finding lands on the same invariant, list every path through it and
fix them in one pass.
