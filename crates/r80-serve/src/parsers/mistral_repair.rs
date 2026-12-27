// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Repairs for Mistral tool calls whose flaw leaves only one possible meaning.

use std::fmt::Write as _;

use r80_engine::tekken_tags::TAG_BREAK;
use serde::de::IgnoredAny;

use super::mistral_tools::{ARGS_TAG, TOOL_CALLS_TAG};

/// Returns `raw` as valid JSON. Fixes raw control characters inside strings and a backslash before a
/// character that JSON does not escape (`"\d+"`, `"\$HOME"`). Stays an error when that would be a guess: a
/// string with such a backslash may also mean `\n` as two characters, as in `"C:\Users\new"`.
pub(super) fn valid_json(raw: &str) -> Result<String, serde_json::Error> {
    let error = match serde_json::from_str::<IgnoredAny>(raw) {
        Ok(_) => return Ok(raw.to_owned()),
        Err(e) => e,
    };
    let mut out = String::with_capacity(raw.len() + 16);
    let mut in_string = false;
    // Seen in the current string: a bare backslash, a JSON escape other than \" and \/, a raw line
    // break, and an escaped one.
    let (mut bare, mut escaped, mut raw_line, mut line) = (false, false, false, false);
    let mut chars = raw.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '\\' if in_string => {
                let next = &raw[at + 1..];
                let hex = |s: &str| s.bytes().take(4).filter(u8::is_ascii_hexdigit).count() == 4;
                let letter = next.starts_with(['\\', 'b', 'f', 'n', 'r', 't'])
                    || next.strip_prefix('u').is_some_and(hex);
                if letter || next.starts_with(['"', '/']) {
                    escaped |= letter;
                    line |= next.starts_with('n');
                    out.push(c);
                    out.extend(chars.next().map(|(_, escaped)| escaped));
                } else if next.starts_with('\'') {
                    return Err(error); // `'` as in JavaScript, or a backslash for the shell
                } else {
                    bare = true;
                    out.push_str("\\\\");
                }
            }
            c if in_string && c < ' ' => {
                raw_line |= c == '\n';
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => {
                if c == '"' {
                    if (bare && escaped) || (raw_line && line) {
                        return Err(error);
                    }
                    (bare, escaped, raw_line, line) = (false, false, false, false);
                    in_string = !in_string;
                }
                out.push(c);
            }
        }
    }
    match serde_json::from_str::<IgnoredAny>(&out) {
        Ok(_) => Ok(out),
        Err(_) => Err(error),
    }
}

/// Closes an object that ended without its last brackets. `None` when it ended inside a string or
/// before its first member: then a part of the arguments is missing.
pub(super) fn close_json(raw: &str) -> Option<String> {
    if !raw.trim_start().starts_with('{') || raw.trim_end().ends_with(['{', '[']) {
        return None;
    }
    let (mut open, mut in_string, mut escape) = (Vec::new(), false, false);
    for b in raw.bytes() {
        match b {
            _ if escape => escape = false,
            b'\\' if in_string => escape = true,
            b'"' => in_string = !in_string,
            b'{' if !in_string => open.push('}'),
            b'[' if !in_string => open.push(']'),
            b'}' | b']' if !in_string => {
                open.pop()?;
            }
            _ => {}
        }
    }
    let closed: String = raw.chars().chain(open.iter().rev().copied()).collect();
    (!in_string && !open.is_empty())
        .then(|| valid_json(&closed).ok())
        .flatten()
}

/// Some Tekken outputs substitute `[ARGS]` for `[CALL_ID]`, and some then leave out the real `[ARGS]`.
/// Only accepts the recognizable ID form immediately followed by an object, with or without `[ARGS]`
/// between them. Never searches inside an argument string or turns a missing object into an empty call.
pub(super) fn mislabeled_call_id(buf: &str) -> Option<(&str, &str)> {
    let suffix = buf
        .strip_prefix("call_")
        .or_else(|| buf.strip_prefix("icall_"))?;
    let len = suffix
        .bytes()
        .take_while(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        .count();
    let (id, rest) = buf.split_at(buf.len() - suffix.len() + len);
    let rest = rest.trim_start();
    let args = rest.strip_prefix(ARGS_TAG).unwrap_or(rest).trim_start();
    (len > 0 && id.len() <= 64 && args.starts_with('{')).then_some((id, args))
}

/// The start of a rejected frame for the log, with every letter as `a` and every digit as `0`: shows
/// what is wrong with the frame, not what the user is working on.
pub(super) fn shape(frame: &str) -> String {
    let mask = |c: char| match c {
        c if c.is_numeric() => '0',
        c if c.is_alphabetic() => 'a',
        c => c,
    };
    let text = frame.chars().filter(|&c| c != TAG_BREAK);
    text.take(160).map(mask).collect()
}

/// Finds what ends the name or the ID at the start of `buf`: the first of `tags`, or the `{` of arguments
/// whose `[ARGS]` is missing (returned as an empty tag). After a `{` only `[TOOL_CALLS]` can still end a head
/// that is no plain name, because the text of a tag may be part of the arguments.
pub(super) fn head_end<'t>(buf: &str, tags: &[&'t str]) -> Option<(usize, &'t str)> {
    let tag = tags
        .iter()
        .filter_map(|&tag| buf.find(tag).map(|pos| (pos, tag)))
        .min_by_key(|&(pos, _)| pos);
    let Some(brace) = buf
        .find('{')
        .filter(|&brace| tag.is_none_or(|(pos, _)| brace < pos))
    else {
        return tag;
    };
    let head = buf[..brace].trim();
    let plain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.');
    if head.len() <= 64 && head.bytes().all(plain) {
        return Some((brace, ""));
    }
    buf.find(TOOL_CALLS_TAG)
        .filter(|_| tags.contains(&TOOL_CALLS_TAG))
        .and_then(|pos| Some((pos, *tags.iter().find(|&&t| t == TOOL_CALLS_TAG)?)))
}

/// Scans a JSON object (`{`/`}`) or array (`[`/`]`) respecting JSON string escapes, returning
/// the exclusive byte offset immediately after the matching closing delimiter.
pub(crate) fn find_balanced_json_end(s: &str, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(open) {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        if b == b'"' {
            in_string = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::mistral_tools::has_mistral_closed_call;
    use super::*;
    use crate::parsers::{OutputStreamParser, ParserFamily};
    use r80_engine::FinishReason;
    use serde_json::{Value, json};

    fn parsed(raw: &str) -> Option<Value> {
        valid_json(raw)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
    }

    #[test]
    fn only_flaws_with_one_meaning_are_repaired() {
        let good = r#"{"a":"x\n\"q\" \\d \u00e9 \/","b":[1,{"c":null}]}"#;
        assert_eq!(valid_json(good).ok().as_deref(), Some(good));
        for (raw, want) in [
            (
                "{\"c\":\"cat <<E\n\tx\r\u{1}\nE\"}",
                json!({"c": "cat <<E\n\tx\r\u{1}\nE"}),
            ),
            (
                r#"{"c":"\d+\.\d \$HOME \x1b[0m é\😀 \"q\" a\/b \u12","d":"\"\\\n"}"#,
                json!({"c": r#"\d+\.\d \$HOME \x1b[0m é\😀 "q" a/b \u12"#, "d": "\"\\\n"}),
            ),
            (
                "{\"c\":\"all:\\n\tgcc \\\\\\n\"}",
                json!({"c": "all:\n\tgcc \\\n"}),
            ),
            (
                "{\"c\":\"find . -name x \\;\nls \\\n -l\"}",
                json!({"c": "find . -name x \\;\nls \\\n -l"}),
            ),
        ] {
            assert_eq!(parsed(raw), Some(want), "{raw}");
        }
        for bad in [
            r#"{"a":"say "hi" now"}"#,
            r#"{"a":1,}"#,
            r#"{a:1}"#,
            r#"{"a":"open}"#,
            r#"{"a":"C:\Users\new"}"#,
            r#"{"a":"\bword\b \d"}"#,
            r#"{"a":"\d \\d"}"#,
            r#"{"a":"\d \u00e9"}"#,
            r#"{"a":"it\'s"}"#,
            "{\"a\":\"printf 'x\\n'\nls\"}",
            "{",
            "",
        ] {
            assert!(valid_json(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn closes_brackets_but_never_a_string() {
        let closed = close_json(r#"{"edits":[{"old":"a}","new":"b"#);
        assert_eq!(closed, None);
        let closed = close_json(r#"{"edits":[{"old":"a}","new":"b""#);
        assert_eq!(
            closed.as_deref(),
            Some(r#"{"edits":[{"old":"a}","new":"b"}]}"#)
        );
        for early in [
            r#"{"path":"#,
            "{",
            r#"{"edits":["#,
            r#"{"a":1,"#,
            "",
            "[1, 2",
        ] {
            assert_eq!(close_json(early), None, "{early}");
        }
        assert_eq!(close_json(r#"{"done":true}"#), None);
        assert_eq!(close_json("}"), None);
    }

    #[test]
    fn the_log_shows_the_frame_but_not_its_words() {
        assert_eq!(
            shape("read[ARGS]{\"päth\":42}\n"),
            "aaaa[aaaa]{\"aaaa\":00}\n"
        );
        assert_eq!(shape(&"x".repeat(900)).len(), 160);
    }

    /// ID, name and arguments.
    type Call = (String, String, Option<Value>);

    /// The calls and the text that a client gets when the stream is split at `cut`, and whether all
    /// calls got lost.
    fn stream(text: &str, cut: usize) -> (Vec<Call>, String, bool) {
        let mut parser = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
        let mut events = parser.push(&text[..cut]);
        events.extend(parser.push(&text[cut..]));
        events.extend(parser.finish());
        let lost = parser.invalid_tool_call(FinishReason::Stop, None);
        let got = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
        let calls = got.tool_calls.into_iter();
        let calls = calls.map(|c| (c.id, c.name, serde_json::from_str(&c.arguments).ok()));
        (calls.collect(), got.content, lost)
    }

    #[test]
    fn flawed_calls_reach_the_client_in_every_split() {
        let read = r#"{"path":"a b.rs","offset":4370}"#;
        let read_args = json!({"path": "a b.rs", "offset": 4370});
        let echo = r#"{"command":"echo '[ARGS]{}' [TOOL_CALLS]x [CALL_ID]"}"#;
        let echo_args = json!({"command": "echo '[ARGS]{}' [TOOL_CALLS]x [CALL_ID]"});
        for (raw, id, args) in [
            (format!("read{read}"), None, &read_args),
            (format!("read {read}\n"), None, &read_args),
            (format!("read[CALL_ID]Ab3{read}"), Some("Ab3"), &read_args),
            (format!("read[CALL_ID]{read}"), None, &read_args),
            (
                format!("read[ARGS]call_9 [ARGS] {read}"),
                Some("call_9"),
                &read_args,
            ),
            (
                format!("read[ARGS]{}", &read[..read.len() - 1]),
                None,
                &read_args,
            ),
            (format!("read{}", &read[..read.len() - 1]), None, &read_args),
            (format!("read{echo}"), None, &echo_args),
            (format!("read[CALL_ID]c1{echo}"), Some("c1"), &echo_args),
        ] {
            let text = format!("[TOOL_CALLS]{raw}");
            assert!(raw.ends_with("4370") || has_mistral_closed_call(&text));
            for (cut, _) in text.char_indices() {
                let (calls, content, lost) = stream(&text, cut);
                assert_eq!((calls.len(), content.trim(), lost), (1, "", false));
                assert_eq!((&*calls[0].1, calls[0].2.as_ref()), ("read", Some(args)));
                assert!(id.is_none_or(|id| calls[0].0 == id));
            }
            if raw.ends_with("4370") {
                continue; // an open object swallows what follows it
            }
            let more = format!("{text}[TOOL_CALLS]ls[ARGS]{{}} done");
            for (cut, _) in more.char_indices() {
                let (calls, content, _) = stream(&more, cut);
                assert_eq!(
                    (calls.len(), content.trim()),
                    (2, "done"),
                    "{more} at {cut}"
                );
                assert_eq!((&*calls[1].1, &calls[1].2), ("ls", &Some(json!({}))));
            }
        }
    }

    #[test]
    fn calls_without_a_clear_meaning_are_refused_in_every_split() {
        for raw in [
            "read",
            "read[CALL_ID]c1",
            "read[ARGS][1, 2",
            "read[ARGS][1, 2]",
            r#"read[ARGS{"path":"a"}"#,
            r#"two words {"path":"[ARGS]{}"}"#,
            r#"read[CALL_ID]two words {"path":"[ARGS]{}"}"#,
            r#"bash{"command":"echo '[ARGS]{}'"#,
            r#"bash[ARGS]{"command":"type C:\Users\new"}"#,
        ] {
            let text = format!("[TOOL_CALLS]{raw}");
            assert!(!has_mistral_closed_call(&text) || raw.ends_with("new\"}"));
            for (cut, _) in text.char_indices() {
                let (calls, content, lost) = stream(&text, cut);
                assert_eq!(
                    (calls.len(), &*content, lost),
                    (0, "", true),
                    "{raw} at {cut}"
                );
            }
        }
        // The next call still counts.
        let (calls, _, lost) = stream("[TOOL_CALLS]two words {\"a\":1}[TOOL_CALLS]ls[ARGS]{}", 0);
        assert_eq!((calls.len(), lost), (1, false));
    }
}
