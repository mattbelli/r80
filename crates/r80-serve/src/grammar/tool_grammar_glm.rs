// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — GLM-5 `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>` grammar.

use std::collections::HashSet;
use std::fmt::Write as _;

use serde_json::Value;

use super::tool_grammar::{
    ToolDefinition, ToolGrammarOptions, append_think_tag_rules, escape_lark_regex_literal,
    lark_literal, normalize_schema_object,
};
use super::tool_grammar_dsml::{
    DsmlStrSpec, StringValContext, attach_root_defs, build_dsml_string_val_spec,
    collect_top_level_variants, resolve_local_ref, schema_is_string,
};

const VALUE_CLOSE: &str = "</arg_value>";
const CALL_CLOSE: &str = "</tool_call>";

/// Calls follow each other without a separator. Arguments keep the order of the schema, which is the
/// order the model reads in its prompt.
pub(super) fn build_glm_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> Result<String, String> {
    let mut g = String::new();
    let think = if opts.allow_optional_think {
        "think_block? "
    } else {
        ""
    };
    let _ = writeln!(g, "start: {think}body");
    let open = escape_lark_regex_literal("<tool_call>");
    if require_call {
        let more = if opts.parallel_tool_calls {
            " tool_call*"
        } else {
            ""
        };
        let _ = writeln!(g, "body: tool_call{more}");
        let _ = writeln!(g, "tool_call: {} fn_call", lark_literal("<tool_call>"));
    } else {
        let _ = writeln!(g, "body: SAFE_TEXT? | prefix_to_tc fn_call");
        let _ = writeln!(g, "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){open}(?s:.*)/");
        let _ = writeln!(g, "prefix_to_tc[lazy]: /(.|\\n)*{open}/");
    }

    let mut calls = Vec::new();
    let mut rules = String::new();
    for (i, tool) in tools.iter().enumerate() {
        let variants = collect_top_level_variants(&tool.parameters, &tool.parameters, 0);
        let variants = if variants.is_empty() {
            vec![tool.parameters.clone()]
        } else {
            variants
        };
        for (v, schema) in variants.iter().enumerate() {
            let tag = format!("{i}_{v}");
            let params = param_rules(&tag, schema, &tool.parameters, &mut rules)?;
            let _ = writeln!(
                rules,
                "call_{tag}: {} {params} {}",
                lark_literal(&tool.name),
                lark_literal(CALL_CLOSE)
            );
            calls.push(format!("call_{tag}"));
        }
    }
    let _ = writeln!(g, "fn_call: {}", calls.join(" | "));
    g.push_str(&rules);
    let _ = writeln!(
        g,
        "glm_any_param: \"<arg_key>\" GLM_KEY \"</arg_key><arg_value>\" glm_value_close"
    );
    g.push_str("GLM_KEY: /[A-Za-z0-9_.\\-]+/\n");
    let _ = writeln!(
        g,
        "glm_value_close[lazy]: /(.|\\n)*{}/",
        escape_lark_regex_literal(VALUE_CLOSE)
    );
    if opts.allow_optional_think {
        append_think_tag_rules(&mut g);
    }
    Ok(g)
}

/// Adds the rules of one argument list to `rules` and returns the sequence that uses them.
fn param_rules(
    tag: &str,
    schema: &Value,
    root: &Value,
    rules: &mut String,
) -> Result<String, String> {
    let properties = schema.get("properties").and_then(Value::as_object);
    let Some(properties) = properties.filter(|p| !p.is_empty()) else {
        let closed = schema.get("additionalProperties") == Some(&Value::Bool(false));
        return Ok(if closed { "" } else { "glm_any_param*" }.to_string());
    };
    let required: HashSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let defs = |name: &str| root.get(name).or_else(|| schema.get(name));
    let mut sequence = Vec::with_capacity(properties.len());
    for (j, (key, raw)) in properties.iter().enumerate() {
        let property = resolve_local_ref(raw, root, 0);
        let rule = format!("p_{tag}_{j}");
        let value = format!("pv_{tag}_{j}");
        let open = lark_literal(&format!("<arg_key>{key}</arg_key><arg_value>"));
        let close = lark_literal(VALUE_CLOSE);
        if schema_is_string(&property) {
            let context = StringValContext {
                rule_tag: tag,
                param_idx: j,
                root_schema: root,
                pclose_esc: &escape_lark_regex_literal(VALUE_CLOSE),
                forbidden_close: VALUE_CLOSE,
                close_literal: VALUE_CLOSE,
                forbid_qwen4_frame_tags: false,
            };
            match build_dsml_string_val_spec(&context, &property)? {
                DsmlStrSpec::GenericClose => {
                    let _ = writeln!(rules, "{rule}: {open} glm_value_close");
                }
                DsmlStrSpec::EmptyOnly => {
                    let _ = writeln!(rules, "{rule}: {open} {close}");
                }
                DsmlStrSpec::RuleRhs { rhs, extra_term } => {
                    let _ = writeln!(rules, "{rule}: {open} {value} {close}\n{value}: {rhs}");
                    rules.push_str(extra_term.as_deref().unwrap_or(""));
                }
                DsmlStrSpec::ClosedRule { rhs, extra_term } => {
                    let _ = writeln!(rules, "{rule}: {open} {value}\n{value}: {rhs}");
                    rules.push_str(&extra_term);
                }
            }
        } else {
            let json_schema = attach_root_defs(
                normalize_schema_object(property),
                defs("$defs"),
                defs("definitions"),
            );
            let json_schema = serde_json::to_string(&json_schema).map_err(|e| e.to_string())?;
            let _ = writeln!(
                rules,
                "{rule}: {open} {value} {close}\n{value}: %json {json_schema}"
            );
        }
        let optional = if required.contains(key.as_str()) {
            ""
        } else {
            "?"
        };
        sequence.push(format!("{rule}{optional}"));
    }
    Ok(sequence.join(" "))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use crate::grammar::{ToolChoice, ToolGrammarOptions, compile_tool_grammar};
    use crate::parsers::ParserFamily;

    #[test]
    fn a_required_call_is_held_to_the_schema() {
        let tools = [
            json!({"type": "function", "function": {"name": "edit", "parameters": {
                "type": "object", "required": ["path", "n"], "properties": {
                    "path": {"type": "string"},
                    "n": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["add", "cut"]},
                    "rows": {"type": "array", "items": {"type": "string"}}}}}}),
            json!({"type": "function", "function": {"name": "ls", "parameters": {
                "type": "object", "properties": {}, "additionalProperties": false}}}),
        ];
        let arg = |k: &str, v: &str| format!("<arg_key>{k}</arg_key><arg_value>{v}</arg_value>");
        let call = |name: &str, args: &str| format!("<tool_call>{name}{args}</tool_call>");
        let check = |tools: &[Value], parallel: bool, text: &str| {
            let mut opts = ToolGrammarOptions::new(ParserFamily::Glm5);
            opts.parallel_tool_calls = parallel;
            compile_tool_grammar(Some(tools), &ToolChoice::Required, opts)
                .unwrap()
                .unwrap()
                .validate(text)
                .is_ok()
        };
        let path = arg("path", "a \"b\"\n<x> & é");
        let edit = call("edit", &format!("{path}{}", arg("n", "3")));
        let full = format!(
            "{path}{}{}{}",
            arg("n", "3"),
            arg("mode", "cut"),
            arg("rows", "[\"a\", \"b\"]")
        );
        let ls = call("ls", "");
        for good in [&edit, &call("edit", &full), &ls, &format!("{edit}{ls}")] {
            assert!(check(&tools, true, good), "{good}");
        }
        for bad in [
            "text",
            &call("edit", &path),
            &call("rm", ""),
            &call("ls", &path),
            &call("edit", &format!("{path}{}", arg("n", "three"))),
            &call(
                "edit",
                &format!("{path}{}{}", arg("n", "3"), arg("mode", "x")),
            ),
        ] {
            assert!(!check(&tools, true, bad), "{bad}");
        }
        assert!(!check(&tools, false, &format!("{edit}{ls}")));
        let open = [json!({"type": "function", "function": {"name": "any"}})];
        assert!(check(&open, true, &call("any", &arg("x", "1"))));
    }
}
