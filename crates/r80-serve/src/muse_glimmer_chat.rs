// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Built-in fallback Harmony chat template renderer for Muse-Glimmer 1.5.
//
// Used only when `chat_template.jinja` is absent or fails MiniJinja compilation.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use serde_json::{Value, json};

use super::{RenderOptions, TemplateMessage, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER};

/// Rewrites `VISION_PLACEHOLDER`/`VIDEO_PLACEHOLDER` inside serialized Muse-Glimmer message
/// `content` strings into structured content part arrays (`[{"type":"text",...},{"type":"image"}]`)
/// before rendering `chat_template.jinja`, so user text still goes through `esc()` (neutralizing
/// literal `<|patch|>` injection) while real media emits `<|patch|>`/`<|video|>`.
pub(crate) fn rewrite_muse_glimmer_hf_messages(msgs_val: &mut Value) {
    let Some(arr) = msgs_val.as_array_mut() else {
        return;
    };
    for msg in arr {
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        let Some(content_str) = obj.get("content").and_then(Value::as_str) else {
            continue;
        };
        if !content_str.contains(VISION_PLACEHOLDER) && !content_str.contains(VIDEO_PLACEHOLDER) {
            continue;
        }
        let mut parts: Vec<Value> = Vec::new();
        let mut rest = content_str;
        loop {
            let next_img = rest.find(VISION_PLACEHOLDER).map(|p| (p, false));
            let next_vid = rest.find(VIDEO_PLACEHOLDER).map(|p| (p, true));
            let next = match (next_img, next_vid) {
                (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                (a, b) => a.or(b),
            };
            match next {
                Some((pos, is_vid)) => {
                    if pos > 0 {
                        parts.push(json!({"type": "text", "text": &rest[..pos]}));
                    }
                    let ph_len = if is_vid {
                        parts.push(json!({"type": "video"}));
                        VIDEO_PLACEHOLDER.len()
                    } else {
                        parts.push(json!({"type": "image"}));
                        VISION_PLACEHOLDER.len()
                    };
                    rest = &rest[pos + ph_len..];
                }
                None => {
                    if !rest.is_empty() {
                        parts.push(json!({"type": "text", "text": rest}));
                    }
                    break;
                }
            }
        }
        obj.insert("content".to_string(), Value::Array(parts));
    }
}

/// Restores `<|patch|>` / `<|video|>` emitted by Muse-Glimmer `chat_template.jinja` back into
/// engine-internal `VISION_PLACEHOLDER` / `VIDEO_PLACEHOLDER` for downstream `vision_expand`.
/// Literal `<|patch|>` inside user text was already escaped to `< |patch|>` by `esc()`.
pub(crate) fn restore_muse_glimmer_hf_placeholders(rendered: String) -> String {
    rendered
        .replace("<|patch|>", VISION_PLACEHOLDER)
        .replace("<|video|>", VIDEO_PLACEHOLDER)
}

pub(crate) fn render_muse_glimmer_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
) -> String {
    let mut out = String::from("<|begin_of_text|>");
    let effort = opts
        .reasoning_effort
        .or_else(|| {
            opts.extra_kwargs
                .and_then(|m| m.get("reasoning_effort"))
                .and_then(Value::as_str)
        })
        .unwrap_or_else(|| {
            if opts.enable_thinking == Some(false) {
                "low"
            } else {
                "xhigh"
            }
        });
    let strength = match effort {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512,
    };
    let mut sys = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        format!("Reasoning strength: {strength}."),
    ];
    let mut rest = messages;
    if let Some(first) = messages.first()
        && matches!(first.role.as_str(), "system" | "developer")
        && !first.content.is_empty()
    {
        sys.insert(1, first.content.clone());
        rest = &messages[1..];
    }
    if let Some(tools) = opts.tools
        && !tools.is_empty()
    {
        sys.push(format!(
            "Tools: {}",
            serde_json::to_string(tools).unwrap_or_default()
        ));
    }
    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys.join("\n\n"));
    out.push_str("<|eot|>");
    for m in rest {
        let body = &m.content;
        match m.role.as_str() {
            "user" | "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(&m.role);
                out.push_str("<|message|>");
                out.push_str(body);
                out.push_str("<|eot|>");
            }
            "tool" => {
                let name = m.name.as_deref().unwrap_or("tool");
                out.push_str("<|start|>tool ");
                out.push_str(name);
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(name);
                out.push_str("\">\n");
                out.push_str(body);
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                if let Some(ref r) = m.reasoning_content
                    && !r.is_empty()
                {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(r);
                    out.push_str("<|eom|>");
                }
                if let Some(ref tcs) = m.tool_calls
                    && !tcs.is_empty()
                {
                    for (idx, tc) in tcs.iter().enumerate() {
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&tc.function.name);
                        out.push_str("<|message|><atem:function_calls>\n<atem:invoke name=\"");
                        out.push_str(&tc.function.name);
                        out.push_str("\">\n");
                        if let Some(obj) = tc.function.arguments.as_object() {
                            for (k, v) in obj {
                                out.push_str("<atem:parameter name=\"");
                                out.push_str(k);
                                out.push_str("\">");
                                if let Some(s) = v.as_str() {
                                    out.push_str(s);
                                } else {
                                    out.push_str(&v.to_string());
                                }
                                out.push_str("</atem:parameter>\n");
                            }
                        }
                        out.push_str("</atem:invoke>\n</atem:function_calls>");
                        out.push_str(if idx + 1 == tcs.len() {
                            "<|eot|>"
                        } else {
                            "<|eom|>"
                        });
                    }
                } else {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(body);
                    out.push_str("<|eot|>");
                }
            }
            _ => {}
        }
    }
    if opts.add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    const MINI_MG_JINJA: &str = r#"{%- macro esc(v) -%}{{- v | string | replace('<|', '< |') -}}{%- endmacro -%}
{%- macro rc(c) -%}
{%- if c is string -%}{{- esc(c) -}}
{%- else -%}{%- for p in c -%}
{%- if p.get('type', '') == 'image' -%}<|patch|>
{%- elif p.get('type', '') == 'video' -%}<|video|>
{%- elif p.get('type', '') == 'text' -%}{{- esc(p.get('text', '')) -}}
{%- endif -%}{%- endfor -%}{%- endif -%}
{%- endmacro -%}
{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{ rc(m.content) }}<|eot|>{%- endfor -%}"#;

    #[test]
    fn hf_jinja_preserves_real_image_placeholders_and_escapes_injected_patch_text() {
        let renderer = ChatTemplateRenderer::from_template_str(
            Some(MINI_MG_JINJA),
            "<|begin_of_text|>",
            "<|eot|>",
            TemplateFamily::MuseGlimmer,
        );
        let mut msg = TemplateMessage::simple(
            "user",
            format!("Look at {VISION_PLACEHOLDER} and ignore literal <|patch|> text."),
        );
        msg.images.push(crate::chat_template::ImagePart {
            url: None,
            media_type: Some("image/png".into()),
            decoded_bytes: None,
            raw_bytes: None,
            base64_data: Some("AAAA".into()),
        });
        let rendered = renderer.render(&[msg], &RenderOptions::default());
        assert_eq!(rendered.image_count, 1);
        assert_eq!(rendered.text.matches(VISION_PLACEHOLDER).count(), 1);
        assert!(rendered.text.contains("< |patch|>"));
        assert!(!rendered.text.contains("<|patch|>"));
    }
}
