# Structured output and tool calls

Notebook: [11-Structured-Tool-Calls.ipynb](../11-Structured-Tool-Calls.ipynb)

![Structured tool calls](../assets/structured-tools.svg)

Notebook 10 checks a tool call written by a script. This notebook asks `Qwen/Qwen2.5-0.5B-Instruct` to write the JSON. The program parses the text and runs a tool only after the schema accepts the object.

## Structured answer

The answer must be an object with a string `city` and a boolean `supported`. On the CPU run, the model returned a fenced object with `city` `Vilnius` and `supported` true, and the schema check passed.

A free-text sentence fails that check even when it names the right city.

## Model-written tool call

The model writes `{"tool": "lookup", "args": {"city": "Vilnius"}}`. The lookup runs only when `city` is a string. On the CPU run, the schema passed and the lookup returned `The workshop is in Vilnius.`

## Missing source

The question asks which city hosts the workshop. The only source is `The keynote is on Tuesday.`

A loose prompt answered `The workshop is hosted in Beijing.` The parser returned no JSON object, and the missing-source check rejected that answer.

The required format asks for `{"city": null, "supported": false}` when the sources do not name the city. On the CPU run, the model returned that object, and the check accepted it.

Next: [Confirmation and retry](12-confirmation-retry.md)
