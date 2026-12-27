// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Keeps the text of a DeepSeek control token apart from the token itself.

//! A file, a tool result or a question may contain `</think>` or `<｜end▁of▁sentence｜>` as plain text.
//! DeepSeek's encoder writes such text with ordinary tokens. [`plain`] marks it with [`TAG_BREAK`]
//! before a prompt is rendered; the tokenizer removes the marks after it has found the real tokens.

use std::borrow::Cow;

use crate::tekken_tags::TAG_BREAK;

/// Grounding tokens that DeepSeek accepts back as control tokens in what the assistant wrote.
const GROUNDING: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

/// Who wrote the text that is marked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Author {
    /// Grounding tokens stay control tokens.
    Assistant,
    /// Users, system prompts, tool results and tool declarations.
    Other,
}

/// `true` when `rest`, which begins with `<` or `｜`, begins like one of DeepSeek's control tokens.
fn starts_control_token(rest: &str) -> bool {
    if let Some(after) = rest.strip_prefix('<') {
        return ["｜", "think>", "/think>", "dsml:", "/dsml:", "|EOT|>"]
            .iter()
            .any(|t| after.starts_with(t));
    }
    rest.starts_with("｜DSML｜")
}

/// Returns `text` with a [`TAG_BREAK`] behind the first character of everything that looks like a
/// control token. Borrows when there is nothing to mark.
pub fn plain(text: &str, author: Author) -> Cow<'_, str> {
    let mut out = String::new();
    let mut copied = 0;
    let mut from = 0;
    while let Some(at) = text[from..].find(['<', '｜']).map(|p| p + from) {
        let rest = &text[at..];
        if author == Author::Assistant
            && let Some(token) = GROUNDING.iter().find(|t| rest.starts_with(**t))
        {
            from = at + token.len();
            continue;
        }
        from = at + rest.chars().next().map_or(1, char::len_utf8);
        if starts_control_token(rest) {
            out.push_str(&text[copied..from]);
            out.push(TAG_BREAK);
            copied = from;
        }
    }
    if copied == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[copied..]);
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tekken_tags::without_tag_breaks;

    #[test]
    fn marks_control_tokens_and_nothing_else() {
        for (text, marked) in [
            ("a < b <thinking> x</div>", "a < b <thinking> x</div>"),
            ("</think>", "<\u{FDD0}/think>"),
            ("<｜User｜>", "<\u{FDD0}｜User｜>"),
            ("</｜DSML｜ calls>", "</｜\u{FDD0}DSML｜ calls>"),
            ("<｜DSML｜ calls>", "<\u{FDD0}｜\u{FDD0}DSML｜ calls>"),
            ("｜", "｜"),
            ("", ""),
        ] {
            let got = plain(text, Author::Other);
            assert_eq!(got, marked);
            assert_eq!(without_tag_breaks(&got), text);
        }
        assert!(matches!(
            plain("no tags here", Author::Other),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn grounding_tokens_survive_only_in_assistant_text() {
        let text = "<｜ref｜>cat<｜/ref｜><think>";
        assert_eq!(
            plain(text, Author::Assistant),
            "<｜ref｜>cat<｜/ref｜><\u{FDD0}think>"
        );
        assert_eq!(
            plain(text, Author::Other),
            "<\u{FDD0}｜ref｜>cat<\u{FDD0}｜/ref｜><\u{FDD0}think>"
        );
    }
}
