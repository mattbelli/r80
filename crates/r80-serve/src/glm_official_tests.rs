// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — GLM-5 prompts and answers against HuggingFace's own rendering of the released template.

use std::collections::BTreeMap;
use std::path::PathBuf;

use r80_engine::tokenizer::OnecatTokenizer;
use r80_vision::VisionModelMetadata;
use serde_json::{Map, Value, json};

use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateFamily};
use crate::openai_types::ChatMessage;
use crate::parsers::{
    OutputStreamParser, ParserFamily, ToolParamSchemaIndex, collect_parsed_events,
};
use crate::vision_input::{collect_message_media, decode_media_part, expand_media_prompt_with};

fn render(renderer: &ChatTemplateRenderer, request: &Value) -> String {
    let messages: Vec<ChatMessage> =
        serde_json::from_value(request["messages"].clone()).expect("messages");
    let messages = ChatMessage::try_into_template_messages(messages).expect("messages");
    let options = RenderOptions {
        add_generation_prompt: request["add_generation_prompt"].as_bool().unwrap_or(true),
        enable_thinking: None,
        reasoning_effort: request["reasoning_effort"].as_str(),
        tools: request["tools"].as_array().map(Vec::as_slice),
        extra_kwargs: request["chat_template_kwargs"].as_object(),
    };
    renderer.render(&messages, &options).text
}

fn first_difference(ours: &str, theirs: &str) -> String {
    let at = ours
        .char_indices()
        .zip(theirs.chars())
        .find(|((_, a), b)| a != b)
        .map_or(ours.len().min(theirs.len()), |((i, _), _)| i);
    let show = |s: &str| {
        s.get(at..)
            .unwrap_or("")
            .chars()
            .take(80)
            .collect::<String>()
    };
    format!("at {at}: ours {:?}, theirs {:?}", show(ours), show(theirs))
}

/// Tools whose schemas name every text argument of `calls`; `None` if one name is used both ways.
fn typed_tools(calls: &[Value]) -> Option<Vec<Value>> {
    let mut tools: BTreeMap<&str, Map<String, Value>> = BTreeMap::new();
    for call in calls {
        let function = &call["function"];
        let arguments: Value = serde_json::from_str(function["arguments"].as_str()?).ok()?;
        let properties = tools.entry(function["name"].as_str()?).or_default();
        for (key, value) in arguments.as_object()? {
            let schema = if value.is_string() {
                json!({"type": "string"})
            } else {
                json!({"type": ["object", "array", "number", "boolean", "null"]})
            };
            if properties
                .insert(key.clone(), schema.clone())
                .is_some_and(|old| old != schema)
            {
                return None;
            }
        }
    }
    let tool = |(name, properties)| json!({"function": {"name": name, "parameters": {"type": "object", "properties": Value::Object(properties)}}});
    Some(tools.into_iter().map(tool).collect())
}

/// Reads an answer back in pieces of `step` characters and compares it with the message it came from.
fn read_back(answer: &str, message: &Value, tools: &[Value], step: usize) -> Result<(), String> {
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(tools));
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Glm5, true, true, true, schemas);
    let mut events = Vec::new();
    let chars: Vec<char> = answer.chars().collect();
    for piece in chars.chunks(step) {
        events.extend(parser.push(&piece.iter().collect::<String>()));
    }
    events.extend(parser.finish());
    let got = collect_parsed_events(ParserFamily::Glm5, events);
    let text = message["content"].as_str().unwrap_or("").trim();
    if got.content.trim() != text {
        return Err(format!("text {:?} instead of {text:?}", got.content));
    }
    let thought = message["reasoning_content"].as_str().unwrap_or("");
    if got.reasoning.as_deref().unwrap_or("").trim() != thought.trim() {
        return Err(format!(
            "thinking {:?} instead of {thought:?}",
            got.reasoning
        ));
    }
    let parse = |s: &str| serde_json::from_str::<Value>(s).unwrap_or(Value::Null);
    let calls: Vec<(String, Value)> = got
        .tool_calls
        .iter()
        .map(|c| (c.name.clone(), parse(&c.arguments)))
        .collect();
    let empty = Vec::new();
    let sent: Vec<(String, Value)> = message["tool_calls"]
        .as_array()
        .unwrap_or(&empty)
        .iter()
        .map(|c| {
            let field = |name: &str| c["function"][name].as_str().unwrap_or("");
            (field("name").to_string(), parse(field("arguments")))
        })
        .collect();
    if calls != sent {
        return Err(format!("calls {calls:?} instead of {sent:?}"));
    }
    Ok(())
}

/// `ONECAT_GLM5_CASES`: requests with HuggingFace's text and token IDs.
/// `ONECAT_GLM5_MODEL`: folder with the released `tokenizer.json` and `chat_template.jinja`.
#[test]
#[ignore = "needs the released tokenizer and a dump of HuggingFace's rendering"]
fn prompts_and_answers_equal_the_released_format() {
    let env = |name: &str| PathBuf::from(std::env::var(name).expect(name));
    let model = env("ONECAT_GLM5_MODEL");
    let raw = std::fs::read_to_string(env("ONECAT_GLM5_CASES")).expect("cases");
    let cases: Vec<Value> = serde_json::from_str(&raw).expect("cases");
    let tokenizer = OnecatTokenizer::from_file(&model.join("tokenizer.json")).expect("tokenizer");
    let released = ChatTemplateRenderer::from_model_paths(&model, &model, "glm_loop", "x");
    assert!(released.has_hf_template());
    let builtin = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Glm5);
    // Without GLM's built-in template behind it, so that a failing released one shows.
    let alone = ChatTemplateRenderer::from_model_paths(&model, &model, "qwen", "x");
    let mut wrong = Vec::new();
    let (mut tokens, mut answers, mut skipped) = (0, 0, 0);
    for case in &cases {
        let theirs = case["text"].as_str().expect("text");
        let ours = render(&released, &case["request"]);
        if ours != theirs {
            wrong.push(format!(
                "{} released: {}",
                case["name"],
                first_difference(&ours, theirs)
            ));
        }
        if render(&alone, &case["request"]) != theirs {
            wrong.push(format!("{}: the released template failed", case["name"]));
        }
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).expect("ids");
        tokens += ids.len();
        if tokenizer.encode_prompt(&ours).expect("encode") != ids {
            wrong.push(format!("{}: other token IDs", case["name"]));
        }
        if case["request"]["chat_template_kwargs"].is_null() {
            let ours = render(&builtin, &case["request"]);
            if ours != theirs {
                wrong.push(format!(
                    "{} built-in: {}",
                    case["name"],
                    first_difference(&ours, theirs)
                ));
            }
        }
        // Every assistant message, as the model would have written it.
        let messages = case["request"]["messages"].as_array().expect("messages");
        let mut rest = theirs;
        for message in messages.iter().filter(|m| m["role"] == "assistant") {
            let empty = Vec::new();
            let calls = message["tool_calls"].as_array().unwrap_or(&empty);
            let Some(at) = rest.find("<|assistant|><think>") else {
                wrong.push(format!("{}: a message is missing", case["name"]));
                break;
            };
            rest = &rest[at + "<|assistant|><think>".len()..];
            let Some(tools) = typed_tools(calls) else {
                skipped += 1;
                continue;
            };
            let ends = ["<|observation|>", "<|user|>", "<|assistant|>", "<|system|>"];
            let end = ends.iter().filter_map(|t| rest.find(t)).min();
            let answer = &rest[..end.unwrap_or(rest.len())];
            let clean = !message["content"].as_str().unwrap_or("").contains("think>")
                && case["request"]["chat_template_kwargs"].is_null();
            for step in [1, 3, 10, 1 << 20] {
                if clean && let Err(e) = read_back(answer, message, &tools, step) {
                    wrong.push(format!("{} answer, pieces of {step}: {e}", case["name"]));
                }
            }
            answers += 1;
        }
    }
    println!(
        "{} conversations, {tokens} tokens, {answers} answers read back, {skipped} skipped",
        cases.len()
    );
    assert!(
        wrong.is_empty(),
        "{} differences:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(12)].join("\n")
    );
}

/// `ONECAT_GLM5_PICTURES`: chats with pictures, and the token IDs and positions that HuggingFace's processor makes.
/// `ONECAT_GLM5_MODEL`: folder with the released `config.json`, `tokenizer.json` and `chat_template.jinja`.
#[tokio::test]
#[ignore = "needs the released tokenizer and a dump of HuggingFace's preparation"]
async fn chats_with_pictures_equal_the_released_format() {
    let env = |name: &str| PathBuf::from(std::env::var(name).expect(name));
    let model = env("ONECAT_GLM5_MODEL");
    let raw = std::fs::read_to_string(env("ONECAT_GLM5_PICTURES")).expect("cases");
    let cases: Vec<Value> = serde_json::from_str(&raw).expect("cases");
    let tokenizer = OnecatTokenizer::from_file(&model.join("tokenizer.json")).expect("tokenizer");
    let renderer = ChatTemplateRenderer::from_model_paths(&model, &model, "glm_loop", "x");
    let meta = VisionModelMetadata::from_model_dirs(&model, &model);
    let http = reqwest::Client::new();
    for case in &cases {
        let messages: Vec<ChatMessage> =
            serde_json::from_value(case["request"]["messages"].clone()).expect("messages");
        let messages = ChatMessage::try_into_template_messages(messages).expect("messages");
        let mut media = Vec::new();
        for part in collect_message_media(&messages) {
            media.push(decode_media_part(&part, &http).await.expect("picture"));
        }
        let pictures = media.len();
        let text = render(&renderer, &case["request"]);
        let encode = |text: &str| {
            let ids = tokenizer.encode_prompt(text)?;
            Ok(ids.into_iter().map(|id| id as i32).collect())
        };
        let ours = expand_media_prompt_with(&text, media, &meta, Default::default(), encode)
            .expect("prompt");
        let ids: Vec<i32> = serde_json::from_value(case["tokens"].clone()).expect("tokens");
        let axes: Vec<[i32; 3]> =
            serde_json::from_value(case["positions"].clone()).expect("positions");
        assert_eq!(ours.prompt_tokens, ids, "{}", case["name"]);
        assert_eq!(ours.mrope_positions, axes, "{}", case["name"]);
        assert_eq!(
            Some(i64::from(ours.mrope_position_delta)),
            case["shift"].as_i64()
        );
        println!(
            "{}: {} tokens, {pictures} pictures",
            case["name"],
            ids.len()
        );
    }
}

#[test]
fn effort_levels_map_to_the_nearest_one_the_model_knows() {
    let builtin = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Glm5);
    let ask = |effort: Value| {
        render(
            &builtin,
            &json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": effort}),
        )
    };
    for (effort, level) in [
        (json!("none"), "Low"),
        (json!("low"), "Low"),
        (json!("medium"), "High"),
        (json!("xhigh"), "Max"),
        (Value::Null, "Max"),
    ] {
        assert_eq!(
            ask(effort),
            format!(
                "[gMASK]<sop><|system|>Reasoning Effort: {level}<|user|>Hi<|assistant|><think>"
            )
        );
    }
}

#[test]
fn broken_arguments_in_the_history_do_not_break_the_prompt() {
    let builtin = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Glm5);
    let request = |arguments: &str| {
        json!({"messages": [{"role": "user", "content": "Go"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "ls", "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": "a", "content": "ok"}]})
    };
    assert!(render(&builtin, &request("")).contains("<think></think><tool_call>ls</tool_call><|"));
    assert!(render(&builtin, &request("{\"a\": ")).contains("<arg_value>{\"a\": </arg_value>"));
}
