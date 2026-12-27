// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — DeepSeek-V4.1 prompts against DeepSeek's own encoder, and HuggingFace `tojson` spelling.

use std::path::PathBuf;

use r80_engine::tokenizer::OnecatTokenizer;
use serde_json::{Value, json};

use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};
use crate::openai::openai_prompt::{ChatPromptInput, prepare_chat_prompt};
use crate::openai_types::ChatMessage;
use crate::parsers::tool_schema::ToolParamSchemaIndex;
use crate::parsers::{OutputStreamParser, ParserFamily, collect_parsed_events};

fn render(renderer: &ChatTemplateRenderer, request: &Value) -> String {
    let messages: Vec<ChatMessage> =
        serde_json::from_value(request["messages"].clone()).expect("messages");
    let input = ChatPromptInput {
        messages,
        tools: request["tools"].as_array().cloned(),
        tool_choice: None,
        parallel_tool_calls: None,
        response_format: None,
        enable_thinking: None,
        reasoning_effort: request["reasoning_effort"].as_str().map(str::to_owned),
        chat_template_kwargs: request["chat_template_kwargs"].as_object().cloned(),
        add_generation_prompt: true,
        min_pixels: None,
        max_pixels: None,
    };
    prepare_chat_prompt(renderer, ParserFamily::DeepSeekV41, input)
        .expect("prompt")
        .rendered
        .text
}

/// `ONECAT_DS41_CASES`: requests with the token IDs of DeepSeek's `encoding.py`.
/// `ONECAT_DS41_MODEL`: folder with `tokenizer.json` and `chat_template.jinja`.
#[test]
#[ignore = "needs the released tokenizer and a dump of official token IDs"]
fn prompts_equal_the_official_encoder() {
    let env = |name: &str| PathBuf::from(std::env::var(name).expect(name));
    let model = env("ONECAT_DS41_MODEL");
    let raw = std::fs::read_to_string(env("ONECAT_DS41_CASES")).expect("cases");
    let cases: Vec<Value> = serde_json::from_str(&raw).expect("cases");
    let tokenizer = OnecatTokenizer::from_file(&model.join("tokenizer.json")).expect("tokenizer");
    let hf = ChatTemplateRenderer::from_model_paths(&model, &model, "deepseek_v41", "x");
    assert!(hf.has_hf_template());
    let builtin =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let mut wrong = Vec::new();
    for case in &cases {
        let official: Vec<u32> = serde_json::from_value(case["tokens"].clone()).expect("tokens");
        for (path, renderer) in [("template", &hf), ("built-in", &builtin)] {
            let text = render(renderer, &case["request"]);
            let ours = tokenizer.encode_prompt(&text).expect("encode");
            if ours != official {
                let at = ours
                    .iter()
                    .zip(&official)
                    .take_while(|(a, b)| a == b)
                    .count();
                let show = |ids: &[u32]| {
                    let to = ids.len().min(at + 30);
                    tokenizer.decode(&ids[at.saturating_sub(5).min(to)..to], false)
                };
                wrong.push(format!(
                    "{path} / {}: token {at}\n  official {:?}\n  ours     {:?}",
                    case["name"],
                    show(&official),
                    show(&ours)
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Key order, spacing and plain characters as in `json.dumps(ensure_ascii=False)`.
#[test]
fn hf_templates_get_python_json_in_the_order_of_the_request() {
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(
            "{% for t in tools %}{{ t.function | tojson }}{% endfor %}{% for k, v in messages[0].tool_calls[0].function.arguments.items() %}|{{ k }}={{ v | tojson(ensure_ascii=False) }}{% endfor %}",
        ),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    let text = render(
        &renderer,
        &json!({
            "messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {
                "name": "edit",
                "arguments": "{\"path\":\"é\",\"edits\":[{\"old\":\"a<b && 'c'\",\"new\":1.0}]}"
            }}]}],
            "tools": [{"type": "function", "function": {"name": "z", "description": "<x> & 'y'", "a": []}}]
        }),
    );
    assert_eq!(
        text,
        r#"{"name": "z", "description": "<x> & 'y'", "a": []}|path="é"|edits=[{"old": "a<b && 'c'", "new": 1.0}]"#
    );
}

/// What the model wrote must come back token for token in the next request of the conversation:
/// otherwise the model reads altered copies of its own calls and the prefix cache ends before them.
#[test]
fn parsed_answers_render_back_to_what_the_model_wrote() {
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let tools = json!([{"type": "function", "function": {"name": "edit", "description": "Edit.", "parameters": {
    "type": "object", "required": ["path", "edits"], "properties": {
        "path": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object"}}, "n": {"type": "number"}
    }}}}]);
    let schemas = ToolParamSchemaIndex::from_raw_tools(tools.as_array().map(Vec::as_slice));
    let call = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit\">\n",
        "<｜DSML｜ parameter name=\"path\" string=\"true\">a \"b\".rs\n</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"edits\" string=\"false\">[{\"oldText\": \"if a < b && c {\\n\\t'é'\", \"newText\": \"</think>\"}]</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"n\" string=\"false\">1.5</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    for (name, answer) in [
        ("call only", format!("Look first.</think>\n\n{call}")),
        (
            "text and call",
            format!("Look first.\n</think>I will edit it.\n\n{call}"),
        ),
        ("empty reasoning", format!("</think>Done:\n\n{call}")),
        ("text only", "Easy.</think>Two\n\nlines.\n".to_string()),
    ] {
        for step in [usize::MAX, 1, 7] {
            let mut parser = OutputStreamParser::with_tool_schemas(
                ParserFamily::DeepSeekV41,
                true,
                true,
                true,
                schemas.clone(),
            );
            let chars: Vec<char> = answer.chars().collect();
            let mut events = Vec::new();
            for piece in chars.chunks(step.min(chars.len())) {
                events.extend(parser.push(&piece.iter().collect::<String>()));
            }
            events.extend(parser.finish());
            let out = collect_parsed_events(ParserFamily::DeepSeekV41, events);
            let calls: Vec<Value> = out.tool_calls.iter().map(|c| json!({
                "id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}
            })).collect();
            let mut assistant = json!({"role": "assistant", "content": out.content, "reasoning_content": out.reasoning});
            if !calls.is_empty() {
                assistant["tool_calls"] = Value::Array(calls);
            }
            let text = render(
                &renderer,
                &json!({
                    "messages": [{"role": "user", "content": "Go."}, assistant, {"role": "user", "content": "Next."}],
                    "tools": tools
                }),
            );
            let text = r80_engine::tekken_tags::without_tag_breaks(&text).into_owned();
            let from = text.find("<｜Assistant｜><think>").expect("answer");
            let rest = &text[from + "<｜Assistant｜><think>".len()..];
            let to = rest
                .find("<｜end▁of▁sentence｜><｜User｜>Next.")
                .expect("end");
            assert_eq!(&rest[..to], answer, "{name}, pieces of {step}");
        }
    }
}
