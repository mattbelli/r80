// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — `tojson` for HuggingFace chat templates, byte-equal to `json.dumps(ensure_ascii=False)`.

//! minijinja's own `tojson` writes no spaces and escapes `<`, `>`, `&` and `'` for HTML. HuggingFace
//! replaces that filter by `json.dumps`, so models have only seen Python's spacing and plain characters.

use std::io;

use minijinja::value::{Kwargs, Value};
use minijinja::{Error, ErrorKind};
use serde::Serialize;
use serde_json::ser::{CompactFormatter, Formatter, PrettyFormatter};

/// `, ` between items, `: ` behind keys, and exponents as `1e-07` and `1e+16`.
struct PythonSpacing;

impl Formatter for PythonSpacing {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(w, first)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }

    fn write_f64<W: ?Sized + io::Write>(&mut self, w: &mut W, value: f64) -> io::Result<()> {
        if value == 0.0 || (1e-4..1e16).contains(&value.abs()) {
            return CompactFormatter.write_f64(w, value);
        }
        let digits = format!("{value:e}");
        let (number, exponent) = digits.split_once('e').unwrap_or((&digits, "0"));
        match exponent.strip_prefix('-') {
            Some(small) => write!(w, "{number}e-{small:0>2}"),
            None => write!(w, "{number}e+{exponent:0>2}"),
        }
    }
}

fn write_json<T: Serialize + ?Sized, F: Formatter>(
    value: &T,
    formatter: F,
) -> serde_json::Result<String> {
    let mut out = Vec::new();
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut out, formatter,
    ))?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// JSON as Python's `json.dumps(value, ensure_ascii=False)` writes it.
pub(crate) fn python_json<T: Serialize + ?Sized>(value: &T) -> serde_json::Result<String> {
    write_json(value, PythonSpacing)
}

/// The `tojson` filter of HuggingFace's template environment: `tojson(ensure_ascii=False, indent=None)`.
/// Other arguments are refused, which selects the built-in family template as before.
pub(crate) fn hf_tojson(value: &Value, args: Kwargs) -> Result<Value, Error> {
    if args.get::<Option<bool>>("ensure_ascii")? == Some(true) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson(ensure_ascii=True) is not supported",
        ));
    }
    let indent = args.get::<Option<usize>>("indent")?;
    args.assert_all_used()?;
    let json = match indent {
        Some(n) => write_json(
            value,
            PrettyFormatter::with_indent(" ".repeat(n).as_bytes()),
        ),
        None => python_json(value),
    };
    json.map(Value::from_safe_string).map_err(|e| {
        Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(e)
    })
}
