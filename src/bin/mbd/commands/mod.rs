//! Registry of `mbd` commands that live in their own files.
//!
//! The built-in commands stay in `src/bin/mbd.rs`. A feature adds commands by editing
//! only its own file in this directory (`region.rs`, `modules.rs` or
//! `geodesic.rs`): append a [`Command`] to that file's `COMMANDS` slice. The
//! argument parser, the per-command option check, the positional-count check,
//! the dispatch and `--help` all read the registry, so nothing else changes.
//!
//! # Adding a command
//!
//! ```ignore
//! use super::Command;
//! use crate::{Args, Result};
//! use catalan_dggs::native::NativeGrid;
//! use serde_json::{Value, json};
//!
//! pub const COMMANDS: &[Command] = &[Command {
//!     name: "trace",
//!     // The whole `--help` line without its newline. It starts with the
//!     // command name, like the built-in lines, which print at column 0.
//!     help: "trace FILE [L]           Cells along a GeoJSON line, in path order",
//!     // New options that take a value (`--edges great-circle`).
//!     value_options: &["edges"],
//!     // New options that take no value (`--second-order`).
//!     flag_options: &[],
//!     // Options already known to `mbd` that this command also accepts. The
//!     // grid options (`--aperture`, `--max-zones`, `-o`, ...) are always
//!     // accepted and need not be listed; the command's own `value_options`
//!     // and `flag_options` are accepted automatically.
//!     allowed_options: &["level", "compact"],
//!     // Inclusive range of arguments after the command name.
//!     positionals: (1, 2),
//!     // `true` when the command writes `-o FILE` itself (binary output);
//!     // its JSON result then goes to standard output.
//!     owns_output: false,
//!     run: trace,
//! }];
//!
//! fn trace(g: &NativeGrid, a: &Args) -> Result<Value> {
//!     let p = a.operands(); // arguments after the command name
//!     let level = crate::selected_level(g, a, p.get(1))?;
//!     let edges = a.option("edges").unwrap_or("great-circle");
//!     let bytes = crate::read_bounded_file(&p[0], 1 << 20, "GeoJSON input")?;
//!     let zones = compute_cells(g, level, edges, &bytes)?;
//!     if a.flag("compact") {
//!         crate::set_document(g, &zones, level)
//!     } else {
//!         crate::ids(g, &zones)
//!     }
//! }
//! ```
//!
//! Errors are returned, never panicked: `main` prints `mbd: <message>` and
//! exits with status 2. A file that grows large may declare its own submodules
//! (`mod codec;` in `modules.rs` resolves to `modules/codec.rs`).
//!
//! Helpers from `src/bin/mbd.rs` available to command files: [`Args`] and its
//! accessors (`operands`, `option`, `flag`, `number`, `crs`, `bbox`), the
//! [`Result`] alias, `ids`, `set_document`, `selected_level`, `csv`,
//! `input_zones` and `read_bounded_file`.
//!
//! The unit tests below check every registered command for a unique name that
//! is not a built-in command, a well-formed help line, a valid positional
//! range and option names that do not clash with the built-in ones.

use crate::{Args, Result};
use catalan_dggs::native::NativeGrid;
use serde_json::Value;

mod geodesic;
mod modules;
mod region;

/// One command contributed by a feature file.
pub struct Command {
    /// The command word, e.g. `"cover"`.
    pub name: &'static str,
    /// The full line shown by `--help`, without a trailing newline.
    pub help: &'static str,
    /// Option names that take a value and are not already known to `mbd`.
    pub value_options: &'static [&'static str],
    /// Option names that take no value and are not already known to `mbd`.
    pub flag_options: &'static [&'static str],
    /// Existing (built-in) option and flag names this command accepts besides
    /// the grid options, which are always accepted.
    pub allowed_options: &'static [&'static str],
    /// Inclusive `(min, max)` count of arguments after the command name.
    pub positionals: (usize, usize),
    /// The command writes `-o FILE` itself; its JSON result goes to stdout.
    pub owns_output: bool,
    /// Executes the command on the configured grid.
    pub run: fn(&NativeGrid, &Args) -> Result<Value>,
}

/// Every registered command, in registration order.
pub fn all() -> impl Iterator<Item = &'static Command> {
    region::COMMANDS
        .iter()
        .chain(modules::COMMANDS)
        .chain(geodesic::COMMANDS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BUILTIN_FLAGS, BUILTIN_VALUE_OPTIONS, HELP_COMMANDS, HELP_OPTIONS};
    use catalan_dggs::{
        geographic::Surface,
        native::{Family, Limits},
    };
    use serde_json::json;
    use std::collections::BTreeSet;

    fn builtin_commands() -> BTreeSet<&'static str> {
        HELP_COMMANDS
            .lines()
            .skip_while(|line| *line != "Commands:")
            .skip(1)
            .filter_map(|line| line.split_whitespace().next())
            .collect()
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn fake_run(_: &NativeGrid, a: &Args) -> Result<Value> {
        Ok(json!({
            "operands": a.operands(),
            "value": a.option("fake-value"),
            "flag": a.flag("fake-flag"),
        }))
    }

    static FAKE: Command = Command {
        name: "fake-test",
        help: "fake-test A [B]          Test-only command",
        value_options: &["fake-value"],
        flag_options: &["fake-flag"],
        allowed_options: &["level"],
        positionals: (1, 2),
        owns_output: true,
        run: fake_run,
    };

    fn grid() -> NativeGrid {
        NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, Limits::default())
            .unwrap()
    }

    #[test]
    fn builtin_command_list_is_read_from_help() {
        let names = builtin_commands();
        assert_eq!(names.len(), 29);
        for name in [
            "info",
            "configuration-snapshot",
            "validate",
            "togeo",
            "path",
        ] {
            assert!(names.contains(name), "{name}");
        }
    }

    #[test]
    fn registered_commands_are_consistent() {
        let builtin = builtin_commands();
        let mut names = BTreeSet::new();
        let mut values = BTreeSet::new();
        let mut flags = BTreeSet::new();
        for c in all() {
            assert!(names.insert(c.name), "duplicate command {}", c.name);
            assert!(!builtin.contains(c.name), "{} shadows a built-in", c.name);
            assert!(!c.name.starts_with('-') && !c.name.is_empty());
            assert!(
                c.help.starts_with(&format!("{} ", c.name)) || c.help == c.name,
                "help line of {} must start with the name",
                c.name
            );
            assert!(!c.help.contains('\n'), "help of {} is one line", c.name);
            assert!(c.positionals.0 <= c.positionals.1, "{}", c.name);
            values.extend(c.value_options.iter().copied());
            flags.extend(c.flag_options.iter().copied());
            for key in c.allowed_options {
                assert!(
                    BUILTIN_VALUE_OPTIONS.contains(key) || BUILTIN_FLAGS.contains(key),
                    "{} allows unknown built-in option {key}",
                    c.name
                );
            }
        }
        for key in &values {
            assert!(!BUILTIN_FLAGS.contains(key), "{key} is a built-in flag");
            assert!(!flags.contains(key), "{key} is both a value and a flag");
            assert!(!key.starts_with('-') && !key.is_empty());
        }
        for key in &flags {
            assert!(!BUILTIN_VALUE_OPTIONS.contains(key), "{key} takes a value");
            assert!(!key.starts_with('-') && !key.is_empty());
        }
    }

    #[test]
    fn help_lists_registered_commands_before_options() {
        assert_eq!(
            crate::help_text(&[]),
            format!("{HELP_COMMANDS}{HELP_OPTIONS}")
        );
        let text = crate::help_text(&[&FAKE]);
        assert_eq!(
            text,
            format!("{HELP_COMMANDS}{}\n{HELP_OPTIONS}", FAKE.help)
        );
        assert!(HELP_OPTIONS.starts_with("Options:\n"));
        assert!(HELP_COMMANDS.ends_with("audit of level L\n"));
    }

    #[test]
    fn parser_learns_registered_options() {
        let argv = strings(&["fake-test", "x", "--fake-value", "v", "--fake-flag"]);
        assert_eq!(
            Args::parse_from(argv.clone(), &[])
                .err()
                .unwrap()
                .to_string(),
            "unknown option --fake-value"
        );
        let a = Args::parse_from(argv, &[&FAKE]).unwrap();
        assert_eq!(a.operands(), ["x".to_string()]);
        assert_eq!(a.option("fake-value"), Some("v"));
        assert!(a.flag("fake-flag"));
        let dup = strings(&["fake-test", "--fake-flag", "--fake-flag"]);
        assert_eq!(
            Args::parse_from(dup, &[&FAKE]).err().unwrap().to_string(),
            "duplicate flag"
        );
    }

    #[test]
    fn registered_options_apply_only_to_their_command() {
        let a = Args::parse_from(strings(&["list", "1", "--fake-value", "v"]), &[&FAKE]).unwrap();
        assert_eq!(
            a.allowed("list", None).err().unwrap().to_string(),
            "option fake-value is not applicable to list"
        );
        let a = Args::parse_from(
            strings(&["fake-test", "x", "--level", "2", "--aperture", "4"]),
            &[&FAKE],
        )
        .unwrap();
        a.allowed("fake-test", Some(&FAKE)).unwrap();
        let a = Args::parse_from(strings(&["fake-test", "x", "--depth", "2"]), &[&FAKE]).unwrap();
        assert_eq!(
            a.allowed("fake-test", Some(&FAKE))
                .err()
                .unwrap()
                .to_string(),
            "option depth is not applicable to fake-test"
        );
    }

    #[test]
    fn execute_checks_count_and_dispatches_to_registry() {
        let g = grid();
        let run = |argv: &[&str]| {
            let a = Args::parse_from(strings(argv), &[&FAKE]).unwrap();
            crate::execute(&g, &a, &[&FAKE]).map_err(|e| e.to_string())
        };
        assert_eq!(
            run(&["fake-test"]).unwrap_err(),
            "incorrect command argument count"
        );
        assert_eq!(
            run(&["fake-test", "a", "b", "c"]).unwrap_err(),
            "incorrect command argument count"
        );
        assert_eq!(
            run(&["fake-test", "a", "b", "--fake-value", "v"]).unwrap(),
            json!({"operands":["a","b"],"value":"v","flag":false})
        );
        // Without the registry entry the name is an unknown command.
        let a = Args::parse_from(strings(&["fake-test", "a"]), &[]).unwrap();
        assert_eq!(
            crate::execute(&g, &a, &[]).unwrap_err().to_string(),
            "unknown command"
        );
        // Built-in commands are unaffected by the registry.
        assert_eq!(
            run(&["distance", "x"]).unwrap_err(),
            "incorrect command argument count"
        );
    }

    #[test]
    fn owned_output_sends_json_to_stdout() {
        let a = Args::parse_from(strings(&["fake-test", "a", "-o", "out.bin"]), &[&FAKE]).unwrap();
        assert_eq!(crate::json_output_path(&a, &[&FAKE]), None);
        let a = Args::parse_from(strings(&["list", "1", "-o", "out.json"]), &[&FAKE]).unwrap();
        assert_eq!(crate::json_output_path(&a, &[&FAKE]), Some("out.json"));
        let a = Args::parse_from(strings(&["list", "1"]), &[&FAKE]).unwrap();
        assert_eq!(crate::json_output_path(&a, &[&FAKE]), None);
    }
}
