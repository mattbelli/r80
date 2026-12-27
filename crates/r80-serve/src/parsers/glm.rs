// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Streaming parser for GLM-5 tool calls.

//! `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`: strings stand there
//! as they are, everything else as JSON, so only the tool's schema tells `3` from `"3"`.
//! String arguments are passed on while they are written; the others when they are closed.

use std::sync::Arc;

use super::hermes_xml::json_escape_contents;
use super::reasoning::partial_tag_overlap;
use super::tool_schema::{
    ParamTypeHint, ToolParamSchemaIndex, format_flat_xml_params, format_xml_param_value,
};
use super::tools::{ToolDelta, make_tool_call_id};

const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const KEY_OPEN: &str = "<arg_key>";
const KEY_CLOSE: &str = "</arg_key>";
const VALUE_OPEN: &str = "<arg_value>";
const VALUE_CLOSE: &str = "</arg_value>";

/// `lower` names a GLM model (`glm_loop`, `GLM-5.4`, ...).
pub(crate) fn is_glm_ident(lower: &str) -> bool {
    lower.contains("glm")
}

/// `text` holds at least one finished call.
pub(crate) fn has_glm_closed_call(text: &str) -> bool {
    text.contains(CALL_CLOSE)
        && GlmToolStreamParser::new(None)
            .push(text)
            .iter()
            .any(|ev| matches!(ev, ToolDelta::Complete { .. }))
}

struct Value {
    key: String,
    hint: ParamTypeHint,
    /// Passed on while it is written.
    streamed: bool,
    /// Bytes of the buffer known to hold no closing tag.
    scanned: usize,
}

enum State {
    Text,
    /// Behind `<tool_call>`, with the whitespace that stood in front of it.
    Name(String),
    /// Between two arguments.
    Args,
    Value(Value),
}

#[derive(Default)]
struct Call {
    name: String,
    /// Set once the call was announced; otherwise it is sent whole, after its arguments were
    /// matched against the schema (`oneOf` tools, strict tools).
    index: Option<usize>,
    fields: usize,
    params: Vec<(String, String)>,
}

enum End {
    At(usize),
    /// A closing tag stands here, but what follows it has not arrived.
    Maybe(usize),
    None,
}

pub(crate) struct GlmToolStreamParser {
    state: State,
    call: Call,
    buf: String,
    next_index: usize,
    schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl GlmToolStreamParser {
    pub(crate) fn new(schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            state: State::Text,
            call: Call::default(),
            buf: String::new(),
            next_index: 0,
            schemas,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        !matches!(self.state, State::Text)
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        self.drain(false, &mut out);
        out
    }

    /// The model stopped by itself.
    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        self.drain(true, &mut out);
        let rest = std::mem::take(&mut self.buf);
        match std::mem::replace(&mut self.state, State::Text) {
            State::Text if rest.is_empty() => {}
            State::Text => out.push(ToolDelta::Text(rest)),
            State::Name(blank) => {
                out.push(ToolDelta::Text(format!("{blank}{CALL_OPEN}{rest}")));
            }
            // Every argument is closed, only the call's own closing tag is missing.
            State::Args => self.close_call(&mut out),
            State::Value(_) => {}
        }
        out
    }

    /// The text was cut off: an open call is dropped.
    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rest = std::mem::take(&mut self.buf);
        match std::mem::replace(&mut self.state, State::Text) {
            State::Text if !rest.is_empty() => vec![ToolDelta::Text(rest)],
            _ => Vec::new(),
        }
    }

    fn drain(&mut self, eof: bool, out: &mut Vec<ToolDelta>) {
        loop {
            let progressed = match &self.state {
                State::Text => self.step_text(out),
                State::Name(_) => self.step_name(out),
                State::Args => self.step_args(out),
                State::Value(_) => self.step_value(eof, out),
            };
            if !progressed {
                return;
            }
        }
    }

    /// Whitespace in front of a call belongs to the call, so it is held until more text follows.
    fn step_text(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let open = self.buf.find(CALL_OPEN);
        let end =
            open.unwrap_or_else(|| self.buf.len() - partial_tag_overlap(&self.buf, CALL_OPEN));
        let text = self.buf[..end].trim_end();
        if !text.is_empty() {
            out.push(ToolDelta::Text(text.to_string()));
        }
        let Some(open) = open else {
            self.buf.drain(..text.len());
            return false;
        };
        let blank = self.buf[text.len()..open].to_string();
        self.buf.drain(..open + CALL_OPEN.len());
        self.state = State::Name(blank);
        true
    }

    fn step_name(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let Some(lt) = self.buf.find('<') else {
            return false;
        };
        let rest = &self.buf[lt..];
        let ended = rest.starts_with(KEY_OPEN) || rest.starts_with(CALL_CLOSE);
        if !ended && (KEY_OPEN.starts_with(rest) || CALL_CLOSE.starts_with(rest)) {
            return false;
        }
        let name = self.buf[..lt].trim();
        if !ended || name.is_empty() {
            // Not a call. The words stay visible.
            if let State::Name(blank) = &self.state {
                let words = &self.buf[..lt];
                out.push(ToolDelta::Text(format!("{blank}{CALL_OPEN}{words}")));
            }
            self.buf.drain(..lt);
            self.state = State::Text;
            return true;
        }
        self.call = Call {
            name: name.to_string(),
            ..Call::default()
        };
        self.buf.drain(..lt);
        self.state = State::Args;
        if self
            .schemas
            .as_ref()
            .is_none_or(|s| s.can_stream_xml_tool(&self.call.name))
        {
            let index = self.announce(out);
            out.push(args(index, "{"));
        }
        true
    }

    fn step_args(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let blank = self.buf.len() - self.buf.trim_start().len();
        self.buf.drain(..blank);
        if self.buf.starts_with(CALL_CLOSE) {
            self.buf.drain(..CALL_CLOSE.len());
            self.close_call(out);
            self.state = State::Text;
            return true;
        }
        if KEY_OPEN.starts_with(self.buf.as_str()) || CALL_CLOSE.starts_with(self.buf.as_str()) {
            // `<arg_key>` itself lands here too and waits for its key.
            return false;
        }
        if !self.buf.starts_with(KEY_OPEN) {
            // Neither an argument nor the end: skip to the next tag.
            let next = self
                .buf
                .char_indices()
                .skip(1)
                .find_map(|(i, c)| (c == '<').then_some(i));
            self.buf.drain(..next.unwrap_or(self.buf.len()));
            return next.is_some();
        }
        let Some(end) = self.buf.find(KEY_CLOSE) else {
            return false;
        };
        let after = self.buf[end + KEY_CLOSE.len()..].trim_start();
        if after.len() < VALUE_OPEN.len() && VALUE_OPEN.starts_with(after) {
            return false;
        }
        let value = after.strip_prefix(VALUE_OPEN).unwrap_or(after);
        let value_at = self.buf.len() - value.len();
        let key = self.buf[KEY_OPEN.len()..end].trim().to_string();
        self.buf.drain(..value_at);
        let hint = self
            .schemas
            .as_ref()
            .map_or(ParamTypeHint::Any, |s| s.param_hint(&self.call.name, &key));
        let streamed = self.call.index.is_some() && hint == ParamTypeHint::String;
        if let Some(index) = self.call.index {
            let comma = if self.call.fields > 0 { "," } else { "" };
            let quote = if streamed { "\"" } else { "" };
            let name = json_escape_contents(&key);
            out.push(args(index, &format!("{comma}\"{name}\":{quote}")));
        }
        self.call.fields += 1;
        self.state = State::Value(Value {
            key,
            hint,
            streamed,
            scanned: 0,
        });
        true
    }

    fn step_value(&mut self, eof: bool, out: &mut Vec<ToolDelta>) -> bool {
        let State::Value(value) = &mut self.state else {
            return false;
        };
        let (end, close) = match value_end(&self.buf, value.scanned, eof) {
            End::At(at) => (at, VALUE_CLOSE.len()),
            // `...text</tool_call>`: the value was never closed, the call was.
            End::None if eof && self.buf.trim_end().ends_with(CALL_CLOSE) => {
                (self.buf.trim_end().len() - CALL_CLOSE.len(), 0)
            }
            waiting => {
                let safe = match waiting {
                    End::Maybe(at) => at,
                    _ => self.buf.len() - held_tail(&self.buf),
                };
                value.scanned = safe;
                if value.streamed
                    && let Some(index) = self.call.index
                    && safe > 0
                {
                    out.push(args(index, &json_escape_contents(&self.buf[..safe])));
                    self.buf.drain(..safe);
                    value.scanned = 0;
                }
                return false;
            }
        };
        let text = &self.buf[..end];
        match self.call.index {
            Some(index) if value.streamed => {
                out.push(args(index, &format!("{}\"", json_escape_contents(text))));
            }
            Some(index) => out.push(args(index, &format_xml_param_value(text, value.hint))),
            None => {
                let key = std::mem::take(&mut value.key);
                self.call.params.push((key, text.to_string()));
            }
        }
        self.buf.drain(..end + close);
        self.state = State::Args;
        true
    }

    fn announce(&mut self, out: &mut Vec<ToolDelta>) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        self.call.index = Some(index);
        out.push(ToolDelta::Start {
            index,
            id: make_tool_call_id(),
            name: self.call.name.clone(),
        });
        index
    }

    fn close_call(&mut self, out: &mut Vec<ToolDelta>) {
        let index = match self.call.index {
            Some(index) => {
                out.push(args(index, "}"));
                index
            }
            None => {
                let index = self.announce(out);
                let call = &self.call;
                let flat = |hint: &dyn Fn(&str) -> ParamTypeHint| {
                    format_flat_xml_params(&call.params, hint)
                };
                // Arguments that break a strict schema still reach the client, whose error
                // message lets the model correct itself. A dropped call would not.
                let json = match self.schemas.as_deref() {
                    Some(s) => s
                        .format_xml_call_args(&call.name, &call.params)
                        .unwrap_or_else(|_| flat(&|key| s.param_hint(&call.name, key))),
                    None => flat(&|_| ParamTypeHint::Any),
                };
                out.push(args(index, &json));
                index
            }
        };
        out.push(ToolDelta::Complete { index });
        self.call = Call::default();
    }
}

fn args(index: usize, delta: &str) -> ToolDelta {
    ToolDelta::ArgsDelta {
        index,
        delta: delta.to_string(),
    }
}

/// A value may itself contain `</arg_value>`: only one in front of the next argument or of the
/// call's end closes it.
fn value_end(s: &str, scanned: usize, eof: bool) -> End {
    let mut from = scanned;
    while let Some(rel) = s[from..].find(VALUE_CLOSE) {
        let at = from + rel;
        from = at + VALUE_CLOSE.len();
        let after = s[from..].trim_start();
        if after.starts_with(KEY_OPEN) || after.starts_with(CALL_CLOSE) {
            return End::At(at);
        }
        if KEY_OPEN.starts_with(after) || CALL_CLOSE.starts_with(after) {
            return if eof { End::At(at) } else { End::Maybe(at) };
        }
    }
    End::None
}

/// Bytes at the end of an open value that may turn out to be a closing tag.
fn held_tail(s: &str) -> usize {
    let trimmed = s.trim_end();
    if trimmed.ends_with(CALL_CLOSE) {
        return s.len() - trimmed.len() + CALL_CLOSE.len();
    }
    partial_tag_overlap(s, VALUE_CLOSE).max(partial_tag_overlap(s, CALL_CLOSE))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::parsers::{OutputStreamParser, ParsedOutput, ParserFamily, collect_parsed_events};

    fn tools() -> Vec<Value> {
        let text = json!({"type": "string"});
        vec![
            json!({"function": {"name": "write", "parameters": {"type": "object", "properties": {
                "path": text, "content": text, "mode": {"type": "integer"}, "tags": {"type": "array"}}}}}),
            json!({"function": {"name": "strict", "strict": true, "parameters": {"type": "object",
                "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}),
        ]
    }

    /// Parses `raw` in pieces of `step` characters and returns the deltas and the result.
    fn run(raw: &str, step: usize, stopped: bool) -> (Vec<String>, ParsedOutput, bool) {
        let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools()));
        let mut parser =
            OutputStreamParser::with_tool_schemas(ParserFamily::Glm5, true, true, true, schemas);
        let chars: Vec<char> = raw.chars().collect();
        let mut events = Vec::new();
        for piece in chars.chunks(step) {
            events.extend(parser.push(&piece.iter().collect::<String>()));
        }
        events.extend(if stopped {
            parser.finish()
        } else {
            parser.finish_truncated()
        });
        let deltas = events
            .iter()
            .filter_map(|ev| match ev {
                crate::parsers::ParsedEvent::ToolArgsDelta { delta, .. } => Some(delta.clone()),
                _ => None,
            })
            .collect();
        let cut = parser.had_truncated_tool_call();
        (
            deltas,
            collect_parsed_events(ParserFamily::Glm5, events),
            cut,
        )
    }

    fn check(raw: &str, reasoning: &str, content: &str, calls: &[(&str, Value)]) {
        for step in [1, 2, 3, 7, 16, 1000] {
            let (_, got, cut) = run(raw, step, true);
            assert!(!cut, "{step}");
            assert_eq!(got.reasoning.as_deref().unwrap_or(""), reasoning, "{step}");
            assert_eq!(got.content, content, "{step}");
            let got: Vec<(&str, Value)> = got
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), serde_json::from_str(&c.arguments).unwrap()))
                .collect();
            assert_eq!(got, calls, "{step}");
        }
    }

    #[test]
    fn calls_reach_the_client_as_they_were_meant() {
        check(
            "plan</think>I look.\n<tool_call>write<arg_key>path</arg_key><arg_value>3</arg_value>\
             <arg_key>content</arg_key><arg_value> a \"b\"\n\\ü </arg_value><arg_key>mode</arg_key>\
             <arg_value>420</arg_value><arg_key>tags</arg_key><arg_value>[\"x\", {\"y\": null}]\
             </arg_value></tool_call><tool_call>list</tool_call>",
            "plan",
            "I look.",
            &[
                (
                    "write",
                    json!({"path": "3", "content": " a \"b\"\n\\ü ", "mode": 420, "tags": ["x", {"y": null}]}),
                ),
                ("list", json!({})),
            ],
        );
        // A call may end the thinking, and tags may stand on lines of their own.
        check(
            "hm<tool_call>write\n<arg_key>mode</arg_key>\n<arg_value>1</arg_value>\n</tool_call>\n",
            "hm",
            "\n",
            &[("write", json!({"mode": 1}))],
        );
    }

    #[test]
    fn tags_inside_a_value_belong_to_the_value() {
        check(
            "</think><tool_call>write<arg_key>content</arg_key><arg_value>a</arg_value>b</tool_call>c\
             <arg_key>d</arg_value></tool_call>",
            "",
            "",
            &[(
                "write",
                json!({"content": "a</arg_value>b</tool_call>c<arg_key>d"}),
            )],
        );
    }

    #[test]
    fn a_missing_closing_tag_does_not_lose_the_call() {
        let want = [("write", json!({"path": "p"}))];
        let open = "</think><tool_call>write<arg_key>path</arg_key><arg_value>p";
        check(&format!("{open}</arg_value>"), "", "", &want);
        check(&format!("{open}</tool_call>"), "", "", &want);
    }

    #[test]
    fn text_that_is_no_call_stays_text() {
        for text in [
            "a <tool_call> b",
            "<tool_call></tool_call>",
            "<tool_call><b>x</b>",
            "x < y <tool",
        ] {
            check(&format!("</think>{text}"), "", text, &[]);
        }
    }

    #[test]
    fn strict_tools_are_sent_whole_and_never_dropped() {
        let call = |v: &str| {
            format!(
                "</think><tool_call>strict<arg_key>n</arg_key><arg_value>{v}</arg_value></tool_call>"
            )
        };
        check(&call("5"), "", "", &[("strict", json!({"n": 5}))]);
        check(&call("five"), "", "", &[("strict", json!({"n": "five"}))]);
        assert_eq!(run(&call("5"), 1, true).0, ["{\"n\":5}"]);
    }

    #[test]
    fn long_strings_arrive_while_they_are_written_and_a_cut_call_is_dropped() {
        let raw = format!(
            "</think><tool_call>write<arg_key>content</arg_key><arg_value>{}",
            "word ".repeat(100)
        );
        let (deltas, _, cut) = run(&raw, 5, false);
        assert!(deltas.len() > 90, "{}", deltas.len());
        assert!(cut);
        assert!(has_glm_closed_call("<tool_call>list</tool_call>"));
        assert!(!has_glm_closed_call(
            "<tool_call>write<arg_key>path</arg_key><arg_value></tool_call>"
        ));
    }
}
