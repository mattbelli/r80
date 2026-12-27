// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — GLM-5 chat prompts: effort levels, and a template for packs that lack the released one.

use serde_json::{Map, Value, json};

/// Used when the released `chat_template.jinja` is missing or fails: the same text for system, user,
/// assistant and tool messages. The renderer has already put tool results in the order of the calls.
pub(super) const GLM5_TEMPLATE: &str = r#"[gMASK]<sop><|system|>Reasoning Effort: {{ (reasoning_effort if reasoning_effort in ['low', 'high'] else 'max') | capitalize }}
{%- if tools %}<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{% for tool in tools %}{% set tool = tool.function if tool.function else tool %}{% if not tool.defer_loading %}{% raw %}{{% endraw %}
{%- set ns = namespace(sep='') %}
{%- for k, v in tool.items() if k not in ['defer_loading', 'strict'] %}{{ ns.sep }}"{{ k }}": {{ v | hf_tojson }}{% set ns.sep = ', ' %}{% endfor %}}
{% endif %}{% endfor %}</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>
{%- endif %}
{%- for m in messages %}
{%- if m.role == 'user' %}<|user|>{{ m.content }}
{%- elif m.role == 'system' %}<|system|>{{ m.content }}
{%- elif m.role == 'tool' %}{% if loop.first or messages[loop.index0 - 1].role != 'tool' %}<|observation|>{% endif %}<tool_response>{{ m.content }}</tool_response>
{%- elif m.role == 'assistant' %}
{%- set text = m.content.split('</think>')[-1] if m.reasoning_content is not string else m.content %}
{%- set thought = m.content.split('</think>')[0].split('<think>')[-1] if m.reasoning_content is not string and '</think>' in m.content else m.reasoning_content %}<|assistant|><think>{{ thought if thought is string }}</think>{{ text.strip() }}
{%- for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}
{%- for k, v in c.function.arguments.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v if v is string else v | hf_tojson }}</arg_value>{% endfor %}</tool_call>
{%- endfor %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|assistant|><think>{% endif %}"#;

/// GLM-5 always thinks and knows the efforts `low`, `high` and `max`; its template takes every other
/// word as `max`. OpenAI's other levels are mapped to the nearest one here, so that `medium` or
/// `none` does not select the longest thinking.
fn glm_effort(ctx: &Map<String, Value>) -> Option<&'static str> {
    match ctx.get("reasoning_effort").and_then(Value::as_str) {
        Some("none" | "off" | "minimal" | "low") => Some("low"),
        Some("medium" | "high") => Some("high"),
        Some(_) => None,
        None => (ctx.get("enable_thinking") == Some(&Value::Bool(false))).then_some("low"),
    }
}

pub(super) fn prepare_glm_context(ctx: &mut Map<String, Value>) {
    match glm_effort(ctx) {
        Some(effort) => ctx.insert("reasoning_effort".into(), effort.into()),
        None => ctx.remove("reasoning_effort"),
    };
    // The template walks over the arguments, so anything but an object would stop it.
    let calls = ctx
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(|m| m.get_mut("tool_calls").and_then(Value::as_array_mut))
        .flatten();
    for call in calls {
        if let Some(arguments) = call.pointer_mut("/function/arguments")
            && !arguments.is_object()
        {
            *arguments = match arguments.take() {
                Value::Null => json!({}),
                Value::String(s) if s.trim().is_empty() => json!({}),
                other => json!({ "arguments": other }),
            };
        }
    }
}
