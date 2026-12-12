"""Feedback templates: reshape a guide's feedback text without touching its score.

WHY THIS EXISTS
---------------
What the optimiser reads matters as much as the score: "score=0.3" teaches
little, "expected X, got Y; missing facts: ..." teaches a lot. Choosing the
feedback format is therefore an experimental variable, and it should be a
config value rather than code edited per task. :class:`FeedbackTemplateGuide`
wraps any guide and renders its feedback through a ``str.format`` template.

Available fields:

* ``{score}``, ``{feedback}`` - the wrapped guide's output;
* ``{task}``, ``{response}``, ``{reference}`` - the call arguments
  (``reference`` is ``info`` when it is not a dict);
* ``{info[key]}`` or plain ``{key}`` for keys of a dict ``info``;
* ``{metrics[name]}`` or ``{metric_<name>}`` - values of
  ``get_score_dict()``, computed only when the template uses them.

Unknown fields are left verbatim (``{missing}``) instead of raising, so one
template can serve tasks whose ``info`` differs. Long values are truncated to
``max_field_chars``. The score is never modified.
"""
from __future__ import annotations

import string
from typing import Any, Dict, Mapping, Optional

try:
    from opto.trainer.guide import Guide as _GuideBase
except Exception:  # pragma: no cover
    _GuideBase = object  # type: ignore[assignment,misc]

__all__ = ["FeedbackTemplateGuide", "render_feedback", "template_fields", "PRESET_TEMPLATES"]

PRESET_TEMPLATES: Dict[str, str] = {
    "raw": "{feedback}",
    "score_first": "Score: {score}\n{feedback}",
    "contrastive": "Task: {task}\nYour answer: {response}\nExpected: {reference}\nScore: {score}\n{feedback}",
}


class _Missing:
    """Placeholder that re-renders itself (with attribute/index access) verbatim."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __getitem__(self, key: Any) -> "_Missing":
        return _Missing(f"{self.text}[{key}]")

    def __getattr__(self, name: str) -> "_Missing":
        if name.startswith("__"):
            raise AttributeError(name)
        return _Missing(f"{self.text}.{name}")

    def __format__(self, spec: str) -> str:
        return "{" + self.text + (":" + spec if spec else "") + "}"

    def __str__(self) -> str:
        return "{" + self.text + "}"


class _SafeFormatter(string.Formatter):
    def __init__(self, max_chars: Optional[int]) -> None:
        super().__init__()
        self.max_chars = max_chars

    def get_value(self, key, args, kwargs):  # type: ignore[override]
        if isinstance(key, int):
            return args[key] if key < len(args) else _Missing(str(key))
        return kwargs[key] if key in kwargs else _Missing(key)

    def get_field(self, field_name, args, kwargs):  # type: ignore[override]
        try:
            return super().get_field(field_name, args, kwargs)
        except (KeyError, IndexError, AttributeError, TypeError):
            return _Missing(field_name), field_name

    def format_field(self, value, format_spec):  # type: ignore[override]
        if isinstance(value, _Missing):
            return format(value, format_spec)
        try:
            text = format(value, format_spec)
        except (ValueError, TypeError):
            text = str(value)
        if self.max_chars is not None and len(text) > self.max_chars:
            text = text[: self.max_chars] + "..."
        return text


def template_fields(template: str) -> set:
    """Top-level field names used by ``template`` (``info[a]`` -> ``info``)."""
    names = set()
    for _, field, _, _ in string.Formatter().parse(template):
        if field:
            root = field.split(".", 1)[0].split("[", 1)[0]
            names.add(root)
    return names


def render_feedback(template: str, max_field_chars: Optional[int] = 2000, **fields: Any) -> str:
    """Render ``template`` with ``fields``; unknown fields stay verbatim."""
    return _SafeFormatter(max_field_chars).vformat(template, (), fields)


class FeedbackTemplateGuide(_GuideBase):  # type: ignore[misc]
    """Wrap a guide and render its feedback through ``template`` (score untouched)."""

    def __init__(self, base: Any, template: str = "{feedback}", *, max_field_chars: Optional[int] = 2000) -> None:
        template = PRESET_TEMPLATES.get(template, template)
        if not isinstance(template, str):
            raise TypeError("template must be a string")
        # Fail fast on malformed templates (unbalanced braces).
        list(string.Formatter().parse(template))
        self._base = base
        self.template = template
        self.max_field_chars = max_field_chars
        self._fields = template_fields(template)
        self._needs_metrics = bool({"metrics"} & self._fields) or any(f.startswith("metric_") for f in self._fields)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)

    def _base_feedback(self, task, response, info, **kwargs):
        fn = getattr(self._base, "get_feedback", None)
        if callable(fn):
            return fn(task, response, info, **kwargs)
        return self._base(task, response, info, **kwargs)

    @property
    def evaluate_with_metrics(self) -> Any:
        """Expose a combined evaluator only when the wrapped guide provides one."""
        evaluate = getattr(self._base, "evaluate_with_metrics", None)
        if not callable(evaluate):
            return None

        def combined(task: Any, response: Any, info: Any) -> tuple[float, str, dict]:
            """Render the template with the same observations used for scoring."""
            score, feedback, metrics = evaluate(task, response, info)
            return score, self._render(task, response, info, score, feedback, metrics), metrics

        return combined

    def get_feedback(self, task: Any, response: Any, info: Any = None, **kwargs: Any) -> tuple[Any, str]:
        if self._needs_metrics and self.evaluate_with_metrics is not None and not kwargs:
            return self.evaluate_with_metrics(task, response, info)[:2]
        score, feedback = self._base_feedback(task, response, info, **kwargs)
        metrics: Dict[str, Any] = {}
        if self._needs_metrics and callable(getattr(self._base, "get_score_dict", None)):
            try:
                metrics = dict(self._base.get_score_dict(task, response, info, **kwargs) or {})
            except Exception:
                metrics = {}
        return score, self._render(task, response, info, score, feedback, metrics)

    def _render(self, task: Any, response: Any, info: Any, score: Any, feedback: Any, metrics: dict) -> str:
        """Render feedback from already computed measurements."""
        fields: Dict[str, Any] = {}
        if isinstance(info, Mapping):
            fields.update({str(k): v for k, v in info.items()})
            fields["info"] = info
            reference = info.get("answer", info.get("reference", info))
        else:
            fields["info"] = info
            reference = getattr(info, "answer", info)
        fields.update({f"metric_{k}": v for k, v in metrics.items()})
        fields.update(task=task, response=response, reference=reference, score=score,
                      feedback=feedback, metrics=metrics)
        return render_feedback(self.template, self.max_field_chars, **fields)

    def get_score_dict(self, task, response, info=None, **kwargs):
        fn = getattr(self._base, "get_score_dict", None)
        if callable(fn):
            return fn(task, response, info, **kwargs)
        score = self.get_feedback(task, response, info, **kwargs)[0]
        return score if isinstance(score, dict) else {"score": float(score)}

    def forward(self, task, response, info=None, **kwargs):
        return self.get_feedback(task, response, info, **kwargs)

    def __call__(self, task, response, info=None, **kwargs):
        return self.get_feedback(task, response, info, **kwargs)

    def metric(self, task, response, info=None, **kwargs):
        return self._base_feedback(task, response, info, **kwargs)[0]
