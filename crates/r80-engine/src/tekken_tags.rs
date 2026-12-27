// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Keeps the text of a Tekken tag apart from the control token of the same name.

//! A file or a question may contain `[INST]` or `[TOOL_CALLS]` as plain text, and the model may write
//! about them. [`TAG_BREAK`] marks such text on its way through a rendered prompt to the tokenizer and
//! on its way from the detokenizer to an output parser. Nobody outside ever sees it.

use std::borrow::Cow;

/// Stands behind the first character of a tag that is only text. This Unicode noncharacter does not
/// occur in exchanged text; the tokenizer and the output parsers remove it.
pub const TAG_BREAK: char = '\u{FDD0}';

/// The control tokens that the detokenizer passes on as text for the output parsers.
const OUTPUT_TAGS: [&str; 5] = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"];

/// Removes every [`TAG_BREAK`].
pub fn without_tag_breaks(text: &str) -> Cow<'_, str> {
    if text.contains(TAG_BREAK) {
        Cow::Owned(text.replace(TAG_BREAK, ""))
    } else {
        Cow::Borrowed(text)
    }
}

/// Appends the text of a message to a rendered prompt. What looks like a control tag stays text.
pub fn push_plain(out: &mut String, text: &str) {
    let mut rest = text;
    while let Some(at) = rest.find(['[', '<']) {
        let (head, tail) = rest.split_at(at + 1);
        out.push_str(head);
        let tag = if head.ends_with('[') {
            continues_tag(tail)
        } else {
            ["s>", "/s>", "unk>", "pad>"]
                .iter()
                .any(|end| tail.starts_with(end))
        };
        if tag {
            out.push(TAG_BREAK);
        }
        rest = tail;
    }
    out.push_str(rest);
}

fn continues_tag(after_bracket: &str) -> bool {
    after_bracket.starts_with(|c: char| c.is_ascii_uppercase() || c == '/')
}

/// Marks tags that the model spelled out. The detokenizer delivers a control token in one piece, and no
/// ordinary token contains a complete tag, so a tag that arrives in several pieces is text.
#[derive(Debug, Default)]
pub struct WrittenTags {
    after_bracket: bool,
}

impl WrittenTags {
    /// Takes the text of one token.
    pub fn mark(&mut self, delta: String) -> String {
        if delta.is_empty() {
            return delta;
        }
        let split = std::mem::replace(&mut self.after_bracket, delta.ends_with('['))
            && continues_tag(&delta);
        if !split && !delta.contains('[') {
            return delta;
        }
        let mut out = String::with_capacity(delta.len() + 2 * TAG_BREAK.len_utf8());
        if split {
            out.push(TAG_BREAK);
        }
        let mut rest = delta.as_str();
        while let Some(at) = rest.find('[') {
            out.push_str(&rest[..at]);
            let tail = &rest[at..];
            let len = match OUTPUT_TAGS.iter().find(|tag| tail.starts_with(**tag)) {
                Some(tag) => tag.len(),
                None => 1,
            };
            out.push_str(&tail[..len]);
            rest = &tail[len..];
            if len == 1 && continues_tag(rest) {
                out.push(TAG_BREAK);
            }
        }
        out.push_str(rest);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_text_never_contains_a_complete_tag() {
        for (text, marked) in [
            ("[INST] a [/INST]", "[\u{FDD0}INST] a [\u{FDD0}/INST]"),
            (
                "<s></s><unk><pad>",
                "<\u{FDD0}s><\u{FDD0}/s><\u{FDD0}unk><\u{FDD0}pad>",
            ),
            ("[[ARGS]", "[[\u{FDD0}ARGS]"),
            (
                "a[0] <span> x < s [b] <|vision_start|> é[",
                "a[0] <span> x < s [b] <|vision_start|> é[",
            ),
            ("", ""),
        ] {
            let mut out = String::new();
            push_plain(&mut out, text);
            assert_eq!(out, marked);
            assert_eq!(without_tag_breaks(&out), text);
        }
    }

    #[test]
    fn a_tag_in_pieces_is_text_and_in_one_piece_a_control_token() {
        let pass = |pieces: &[&str]| {
            let mut tags = WrittenTags::default();
            pieces
                .iter()
                .map(|p| tags.mark((*p).to_string()))
                .collect::<String>()
        };
        let call = [
            "[THINK]",
            "x",
            "[/THINK]",
            "[TOOL_CALLS]",
            "read",
            "[ARGS]",
            "{\"a\":[",
            "1]}",
        ];
        assert_eq!(pass(&call), call.concat());
        assert_eq!(
            pass(&["see [", "TOOL", "_C", "ALLS", "]"]),
            "see [\u{FDD0}TOOL_CALLS]"
        );
        assert_eq!(pass(&["[/", "TH", "INK", "]"]), "[\u{FDD0}/THINK]");
        assert_eq!(pass(&["[", "", "ARGS", "]"]), "[\u{FDD0}ARGS]");
        assert_eq!(pass(&["[", "[ARGS]", "{}"]), "[[ARGS]{}");
        assert_eq!(pass(&["[", "x", "A", "[A", "-Z]"]), "[xA[\u{FDD0}A-Z]");
    }
}
