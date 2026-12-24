# VTable Hunter

Find, score and type C++ virtual function tables in binaries that give Binary Ninja no RTTI to
start from: MSVC `/GR-` and GCC/Clang `-fno-rtti` builds, stripped firmware and malware, and
Windows binaries whose public PDB names each `vftable` but leaves its `Class::VTable` type
empty.

Binary Ninja's built-in virtual table analysis works from RTTI (MSVC complete object locators
or Itanium typeinfo). VTable Hunter adds a search that does not need RTTI: it searches the data
for tables, confirms them with the constructors and destructors that store them, explains
every decision with a score and its evidence, and types what it is confident about in one undo
step:

```
struct class_140003a10::VTable           // 4 slots, confidence 85
{
    void (* vfunc_0)(struct class_140003a10* this);
    int64_t (* vfunc_1)(struct class_140003a10* this, int32_t arg2);
    ...
};
struct class_140003a10 { struct class_140003a10::VTable* vtable; };
```

## Features

* The search needs no RTTI: runs of code pointers in read-only and RELRO data (`.rdata`,
  `.rodata`, `.data.rel.ro`, `__const`; writable data on request) are split into tables at
  code and data references, virtual table symbols, null and non-code slots and Itanium
  offset-to-top/typeinfo headers. Splitting at references and symbols separates two MSVC
  tables laid out back to back.
* Tables are confirmed by vptr stores: the Medium Level IL of every function that references a
  table is read for stores of the table's address into an object (`[this + offset] = &table`),
  also through register copies, `this + offset` arithmetic and GOT or import entries in
  position-independent code. Constructors inlined into their callers count too: a store into a
  local object (`var_28 = &table`, with `Base::Base(&var_28)` before it) or into the result of
  a call such as `operator new`.
* Each table gets a confidence from 0 to 100 from documented weights (see [How tables are
  scored](#how-tables-are-scored)); the preview lists the evidence of every table.
* The types written are a `Class::VTable` structure with one function-pointer member per slot
  (the slot function's own type, with its first parameter typed as `Class* this` and its
  calling convention, stack adjustment, no-return and pure flags and parameter locations kept)
  and a class structure with typed vptr members at offset 0 and at every secondary vptr
  offset. Anonymous classes are named `class_<address>`. A table that an earlier run typed
  keeps the class name that run recorded for it while that run's own `Class::VTable` type is
  still applied there unchanged; a `Class::VTable` structure with members that you or another
  analysis applied (often a base class's type on a derived table) names no class, and a class
  name that a symbol now gives to another table goes to that table. Functions created at slot
  targets in ARM binaries use the mode the slot selects (ARM or Thumb).
* When the PDB has no vtable record, Binary Ninja's PDB import types each
  `` Class::`vftable' `` with an empty or unresolved `Class::VTable`. Those exact types are
  filled; the report shows how many empty `*::VTable` types there were before and how many are
  left after.
* `??_7...6B@`, `` X::`vftable'{for `Y'} ``, `_ZTV...`, `vtable for X` and
  `` _vtable_for_X[{for `Y'}] `` symbols give class names and exact table starts. The
  `{for Base}` tables of one class are one class; while no vptr store says at which offset
  such a table sits, it is typed as `Class::VTable_for_Base` without a member in the class
  structure.
* Without RTTI, base classes come from constructor and destructor calls (`Derived::Derived`
  calls `Base::Base(this + offset)`), and from one table overwriting another in one function,
  oriented by pure-virtual slots or by shared slots and a longer table. When calls disagree,
  constructors count first (a destructor that inlines its base's destructor often lost its own
  vptr store). The hierarchy appears in the report, in the table comments and in function
  names (default-named virtual functions become `Class::vfunc_N` of the base-most class that
  holds them at that index).
* Tables whose data already has a structure with members (Binary Ninja's RTTI analysis, a PDB,
  another plugin, your own) or a type you set are kept, and so are tables that start inside
  such a data variable or would cover the start of one. Names that are not analysis defaults
  are kept, and a later run keeps what an earlier run typed. A class structure an earlier run
  defined only gains the vptr members it lacks, and only while it is unchanged: once you edit
  it (or define your own type of that name after an Undo), it is yours and is left alone.

## Installation

Install it from the Extension Manager (Plugins > Manage Extensions) once it is listed there,
or clone this repository into your Binary Ninja user plugins folder (Plugins > Open Plugin
Folder...) and restart Binary Ninja:

```
git clone https://github.com/y637F9QQ2x/vtable-hunter
```

There are no dependencies beyond the Python standard library and Binary Ninja's Python 3
(3.10 or newer); Binary Ninja build 10601 or newer is required.

## Usage

Run the commands after the initial analysis has finished (the search needs the functions
analysis found). They run in the background with Cancel, and only one runs per view at a
time.

| Command | What it does |
| --- | --- |
| **Plugins > VTable Hunter > Find VTables (Preview)** | Finds and scores every table and shows the report; nothing in the view changes. |
| **Plugins > VTable Hunter > Find and Apply VTables** | Finds every table and types those at or above the minimum confidence (status `apply` or `fill` in the report), then shows the report. All changes are one undo step; cancelling reverts them. |
| **Plugins > VTable Hunter > Type VTable Here** | Types the table that starts at the current address, without a confidence threshold and from one slot on (undiscovered code included). Existing types with members are still kept. On an Itanium vtable group the cursor may also be on the offset-to-top slot. |
| **Plugins > VTable Hunter > Export VTable Report...** | Asks for a file, finds and scores every table as the preview does, and saves all of them there: CSV (one row per table: address, end, class, type, slots, confidence, status, existing type, section, vptr offset, symbol, bases and evidence, then one row per note with status `note` and the note in the evidence column), or JSON when the name ends in `.json` (the same per table, plus the hierarchy edges, the notes and the statistics). The report lists at most 2000 tables and 2000 hierarchy edges; the export lists all of them. Nothing in the view changes. |

Each table in the report has one status:

| Status | Meaning |
| --- | --- |
| `apply` | Typed by Find and Apply VTables. |
| `fill` | Its data references an empty or unresolved `*::VTable` type, which is filled under that exact name. |
| `below-threshold` | Scored under the minimum confidence. |
| `too-short` | Fewer slots than the minimum, with no store and no symbol. |
| `kept-typed` | Already typed with a structure that has members. |
| `kept-user` | Typed by you with something else. |
| `kept-ours` | Typed by an earlier run. |
| `shared` | References the same empty type as a table that fills it. |

A typed table gets a `Class::VTable` structure, a data variable of that type, a symbol
`Class::vtable` (`Class::vtable_<offset>` for a secondary table) where only an analysis
default name was, `[vtable-hunter]` comment lines and a `VTable Hunter` tag. Functions are
created at slot targets that analysis has not found yet.

The tables and types a run wrote are kept in the view's metadata, readable with
`bv.query_metadata("vtable_hunter.state")`:
`{"version": 1, "tables": [[address, class, slots, confidence], ...], "types": [names],
"fingerprints": {name: digest}}`. The digest covers a type's width and member offsets and
names; a type whose definition no longer matches it is not treated as this plugin's. The
state is written inside the same undo step as the types.

## Settings

The settings are under Settings > VTable Hunter:

| Setting | Key | Default | Effect |
| --- | --- | --- | --- |
| Minimum confidence | `vtable_hunter.minConfidence` | 60 | Find and Apply VTables types a table only when its score (0 to 100) is at least this. |
| Minimum slots without a constructor | `vtable_hunter.minSlots` | 2 | A table with fewer slots (1 to 64) is only typed when code stores its address or a symbol names it. |
| Search writable data | `vtable_hunter.scanWritable` | off | Also search writable data sections such as `.data` (tables there score 25 lower than in read-only data). |
| Create functions at slot targets | `vtable_hunter.createFunctions` | on | Creates a function at each slot of a typed table that points to code analysis has not found. |
| Name virtual functions | `vtable_hunter.nameFunctions` | on | Names default-named slot functions `Class::vfunc_N` after the base-most class whose table holds them at that index (`Class::vfunc_<offset>_N` for a secondary table, `Class::vfunc_for_<Base>_N` for a `{for Base}` table at an unknown offset). Functions shared by unrelated tables or found at different indices are not named. |
| Comment tables | `vtable_hunter.commentTables` | on | Comments each typed table with its class, base classes and evidence (`[vtable-hunter]` lines; other comment text is kept). |
| Tag tables | `vtable_hunter.tagTables` | on | Tags each typed table with the `VTable Hunter` tag type. |
| Maximum tables | `vtable_hunter.maxTables` | 100000 | Stops after this many candidate tables (1 to 1000000). |
| Show report after applying | `vtable_hunter.showReport` | on | Shows the Markdown report after Find and Apply VTables and Type VTable Here (the preview always shows it). |

## How tables are scored

| Evidence | Weight |
| --- | --- |
| A vptr store at offset 0 of a parameter (a constructor or destructor) | +45 |
| A vptr store at offset 0 of a local object or of the result of a call (an inlined constructor) | +40 |
| A vptr store beside a primary vptr store (a secondary vptr) | +35 |
| Any other store of the table's address | +15 |
| Code references but no store | +10 |
| A reference through a GOT entry | +10 |
| A virtual table symbol, or a `*::VTable` type reference | +45 |
| An Itanium header with a non-zero offset-to-top or typeinfo | +15 |
| An Itanium header of two zero words | +5 |
| In a read-only or RELRO data section | +10 |
| In writable data | -15 |
| Fraction of slots that are known functions | up to +20 |
| Each slot of undiscovered code | -5 (at most -20) |
| A pure-virtual slot (`_purecall`, `__cxa_pure_virtual`) | +5 |
| Part of a recovered base class relation | +5 |

Only the strongest kind of store counts, and a one-slot table with neither a store nor a
symbol is capped at 30. A secondary vptr offset counts only when it is pointer-aligned and
at most 16 MiB.

The tests measure accuracy on generated class forests of 200 classes each, for MSVC x64 and
x86, Itanium x86-64 with GOT references, ARM Thumb and big-endian 32-bit, with decoys. A
second set of forests has the shapes of optimized builds: 40% of the leaf classes are only
constructed inline (into the result of `operator new` or into a local), 30% of the
destructors store no vptr, some abstract roots are `novtable` (they have no table),
identical functions are folded into shared slots and 10% of the slot targets were not found
by analysis. At the default threshold the tests require:

| Measure | Generated forests | Optimized-build forests |
| --- | --- | --- |
| Tables with exact boundaries | at least 95% | at least 88% |
| Typed tables that are real | at least 98% | at least 98% |
| Tables a constructor stores, with exact boundaries | all | - |
| Base relations found | all that have constructor-call evidence | at least 95% |
| Inlined constructions found | - | all |
| Inverted base relations | 0 | 0 |
| Typed decoys | 0 | 0 |

The current generated forests reach 100% on every percentage measure. The misses in the optimized-build
forests are tables that undiscovered slots pull under the threshold. One such forest also
runs end to end through the adapter, whose reading of the Medium Level IL must give the same
plan as the ground truth.

## Limitations

* Two MSVC tables laid out back to back stay merged when nothing references the start of
  the second one (no constructor stores it and no symbol names it). With a public PDB the
  `??_7` symbols give the exact boundaries.
* Code that references the middle of a table (a devirtualized slot load) splits it; the
  tail scores low and is not typed by default.
* Other function-pointer tables (C structs of callbacks, Rust trait objects, Delphi or Swift
  metadata) look like virtual tables. They usually score below the default threshold and
  appear only in the preview, but a struct of callbacks stored at offset 0 of an object
  (also a local one), or next to a vptr, scores like one. Initializer arrays (`.init_array`,
  `.ctors`, `__mod_init_func`) and GOT/IAT sections are not searched. In PE files the
  linker merges the import address table and the CRT initializer tables (`.CRT$X*`) into
  `.rdata`: the IAT slots (each carries an import address symbol) and the tables between
  `__xc_a` and `__xt_z` (when a PDB names them) are skipped; anything else there is searched
  and scores low.
* A polymorphic member object constructed inline at a non-zero offset is taken for a
  secondary vptr in MSVC binaries (Itanium headers tell the two apart).
* Virtual inheritance is not modelled: construction vtables and VTTs appear as separate
  anonymous tables, and virtual base and vcall offsets are left alone (a `_ZTV` or
  `vtable for` symbol of such a class still names the table that follows them when at most
  64 such offsets, each pointer-aligned and at most 16 MiB, precede its offset-to-top word
  and that word is 0; with more, the symbol names no table).
* Base classes are reported, commented and used for function names; class structures get
  only the vptr members (no `__base` inheritance and no data members), sized up to the last
  vptr.
* The IL is read in instruction order without following control flow. A store into a stack
  variable counts as an inlined constructor only when the function also takes that
  variable's address (passes `&var` to a constructor, a method or a destructor); a local
  object that analysis splits into several stack variables loses the link between its
  vptrs.
* Slots that point to code analysis has not found lower the score, so a table whose slots
  mostly point to undiscovered code (common in stripped firmware) can stay below the default
  threshold even with a constructor store, and a single slot of undiscovered code is not
  searched as a table at all. Type VTable Here, or a lower Minimum confidence, types it; the
  functions are then created.
* The work is capped, and the report notes every cap that was hit:
  * At most 256 MiB of the binary, and at most twice the file's size plus 1 MiB, is read.
  * 4194304 code-pointer slots are kept (packed, 9 bytes each), and the candidate tables hold
    at most 2097152 of them together.
  * A run of more than 65536 code pointers is cut into several runs, and a table keeps at most
    4096 slots.
  * One ranged reference query returns at most 4096 references. A busier range is split and
    asked again, so only a single slot with more references is cut.
  * The IL of at most 20000 functions is read. Past that, each table first gets one function
    that references it, and a table none of whose functions was read says so first in its
    evidence (its score then lacks the vptr store evidence).
  * Per function, the IL walk reads at most 100000 instructions, 256 calls and 4096 vptr
    stores; over the whole run, at most 1048576 stores and as many calls.
  * In front of `_ZTV` and `vtable for` symbols, at most 1048576 virtual base and vcall offset
    words are read for all symbols together, and the hierarchy's cycle checks read at most
    33554432 base entries together (past that, an edge that would need a check is dropped).
  * A location that more than 64 different tables are stored to in a row is left unresolved.
  * Base offsets above 16 MiB are ignored.
* Pointers that Binary Ninja did not relocate (for example unapplied chained fixups) match
  no function, so no table is found.
* Accuracy is measured on synthetic layouts generated by the tests; on real binaries, check
  the preview before applying.

## Prior art

Finding virtual function tables without RTTI is a problem that others studied and solved in
other tools before this plugin existed, and they deserve the credit. This plugin is a
modest, independent helper that brings part of that approach to Binary Ninja. Many thanks
to the authors of:

- Binary Ninja's built-in RTTI and VFT analysis and its PDB import (Vector 35, source in
  [binaryninja-api](https://github.com/Vector35/binaryninja-api), MIT license), which recover
  classes and virtual function tables from MSVC and Itanium RTTI and name `??_7` vftables
  from PDB symbols. Tables they typed are left as they are; this plugin fills a
  `Class::VTable` type only when it has no members.
- [Itanium C++ ABI](https://github.com/whitequark/binja_itanium_cxx_abi) by whitequark (0BSD),
  which sizes and types `_ZTV` vtables in Binary Ninja, secondary vtables included. Tables it
  typed are kept; this plugin uses `_ZTV` symbols for class names and table boundaries.
- [skald](https://github.com/patacca/skald) by patacca (GPL-3.0), which types Itanium RTTI
  vtables in Binary Ninja.
- [Class Informer](https://github.com/NightfallCT/Class-Informer-Binary-Ninja) by NightfallCT
  (MIT license), [ClassyPP](https://github.com/CySHell/ClassyPP) by CySHell (MIT license) and
  [MSVC](https://github.com/0x1F9F1/binja-msvc) by Brick (MIT license), which reconstruct
  classes from MSVC RTTI in Binary Ninja, and [devi](https://github.com/murx-/devi_binja) by
  murx- (MIT license, declared in its plugin.json), which resolves virtual calls from an
  execution trace.
- [radare2](https://github.com/radareorg/radare2) by radareorg (LGPL-3.0), whose `av` commands
  list vtables found without RTTI.
- [OOAnalyzer](https://github.com/cmu-sei/pharos), part of Pharos by the Carnegie Mellon
  University Software Engineering Institute (BSD-style SEI license), which recovers C++
  classes, also without RTTI, and imports them into Ghidra and IDA.
- [Structor4Ghidra](https://github.com/overkazaf/Structor4Ghidra) by overkazaf (Apache-2.0),
  which recovers vtables and class hierarchies of `-fno-rtti` programs in Ghidra;
  [IDAVtableRecovery](https://github.com/Strilk-Labs/IDAVtableRecovery) by Strilk Labs (MIT
  license), which scores RTTI-less vtable candidates in IDA with constructor-store checks; and
  [IDA-VTableExplorer](https://github.com/K4ryuu/IDA-VTableExplorer) by K4ryuu (MIT license),
  which annotates `_ZTV` and `??_7` vtables in IDA.
- [HexRaysCodeXplorer](https://github.com/REhints/HexRaysCodeXplorer) by REhints (GPL-3.0,
  per its README), [HexRaysPyTools](https://github.com/igogo-x86/HexRaysPyTools) by igogo-x86
  and [ida_medigate](https://github.com/medigateio/ida_medigate) by Medigate, which work with
  vtables and classes during type reconstruction in IDA (the repositories of the last two
  state no license).
- [Marx](https://github.com/RUB-SysSec/Marx) by the Ruhr University Bochum Systems Security
  group (MIT license; Pawlowski et al., NDSS 2017), which recovers class hierarchies without
  RTTI.
- Jack Halon's article
  [Reconstructing C++ VTables in Binary Ninja](https://jhalon.github.io/side-channel/cpp-vtables-binary-ninja),
  which walks through the manual workflow this plugin automates, including how easily two
  consecutive tables are read as one.

No code from these projects is used; this implementation follows the public
[Itanium C++ ABI](https://itanium-cxx-abi.github.io/cxx-abi/abi.html) specification (virtual
table layout) and Binary Ninja's documented type and symbol conventions. This plugin is
not affiliated with or endorsed by any of these projects, their authors or Vector 35.

## Development

The search lives in `vtable_hunter/core/` and uses only the Python standard library: the
bounds-checked memory model (`memory`), the code map (`codemap`), symbol names (`names`),
the run search and splitting (`scan`), the walk over one function's Medium Level IL for
vptr stores and constructor calls (`ilwalk`, which reads the instructions as Binary Ninja's
Python API presents them without importing it), the hierarchy (`hierarchy`), the scoring
(`score`), the plan (`plan`), the reports (`report`) and the pipeline (`hunt`).
`vtable_hunter/bn_adapter.py` gathers the facts from a view (memory, functions, symbols,
references, the IL of the functions that reference tables, existing types) and writes the
plan back; `vtable_hunter/plugin.py` registers the commands and settings.

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

The tests run against a stand-in for the Binary Ninja Python API in
`tests/fake_binaryninja/`, which models views, symbols, functions with Medium Level IL,
ranged references, data variables, named types, tags, metadata and undo transactions.
`tests/vtfixtures.py` generates every test binary in memory: MSVC `/GR-` layouts for x64 and
x86, Itanium `-fno-rtti` groups for x86-64 (with GOT references and multiple inheritance),
ARM Thumb and big-endian 32-bit, PDB-style symbols, random class forests with ground truth
(also with the shapes of optimized builds), and decoys (jump tables, initializer arrays,
callback structs, strings, stray code pointers). No compiled binaries are bundled. Core line
and branch coverage of at least 90% is enforced (`fail_under = 90` in `pyproject.toml`), and a
seeded fuzz test runs at least 2000 mutations through every parser (also hostile symbols, code maps, region shapes, search
ranges and type states). The default run asserts the work caps functionally (bounded
output, counted work and cancellation checks); the CPU-time bounds per fuzz iteration and
per test are asserted only when `VTABLE_HUNTER_PERF=1` is set.

Opt-in environment variables of the tests:

| Variable | Effect |
| --- | --- |
| `BN_PYTHON_API` | The directory that contains `binaryninja/` of a Binary Ninja installation, for `tests/test_api_conformance.py` (the usual installation folders are tried without it; the test is skipped when none is found). |
| `VTABLE_HUNTER_PERF` | `1`: the CPU-time checks, all off by default: a benchmark that searches 64 MiB of synthetic read-only data under a generous bound, the bound per fuzz iteration and per fuzz test, and the bound of the linear-scan test (these catch algorithmic regressions only). |

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license), copied
  unmodified as its header invites; its notice is in `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and contains no code
  of Binary Ninja, but it repeats names, signatures and enumeration values of the Binary
  Ninja Python API ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api),
  MIT license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.
- The tests use only synthetic data that they generate themselves; no third-party code or
  data is included.

MIT, see [LICENSE](LICENSE).
