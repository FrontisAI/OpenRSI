"""Split previously assembled task prompts into their source fields."""

def split_legacy_public_prompts(
    public_system_prompt: str, public_user_prompt: str
) -> tuple[str, str, str, str]:
    """
    Split legacy fully-assembled prompts into the 4 fragments expected by the aligned templates:

    - task_description: between "Task Description:" and "Data Preview:"
    - data_description: between "Data Preview:" and "Output Instructions:"
    - public_user_prompt: starting from "Output Instructions:" (inclusive)
    - public_system_prompt: the legacy system prompt with the first line removed
      (to avoid duplicating the template's first line)

    If the legacy markers are not found, returns empty descriptions and keeps the prompts unchanged.
    """

    user_text = (public_user_prompt or "").strip()
    task_marker = "Task Description:"
    data_marker = "Data Preview:"
    output_marker = "Output Instructions:"

    task_index = user_text.find(task_marker)
    data_index = user_text.find(data_marker)
    output_index = user_text.find(output_marker)
    if (
        task_index == -1
        or data_index == -1
        or output_index == -1
        or not (task_index < data_index < output_index)
    ):
        return "", "", (public_system_prompt or "").strip(), user_text

    task_description = user_text[task_index + len(task_marker) : data_index].strip()
    data_description = user_text[data_index + len(data_marker) : output_index].strip()
    extracted_public_user_prompt = user_text[output_index:].strip()

    system_text = (public_system_prompt or "").strip()
    legacy_prefix = "You are a Kaggle Grandmaster attending a high-stakes competition."
    if system_text.startswith(legacy_prefix):
        _, _, system_text = system_text.partition("\n")

    return task_description, data_description, system_text, extracted_public_user_prompt
