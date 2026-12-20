# Confirmation and retry

Notebook: [15-Confirmation-And-Retry.ipynb](../15-Confirmation-And-Retry.ipynb)

![Confirmation and retry](../assets/confirmation-retry.svg)

A lookup only reads a document. A send delivers a message, so it waits for an explicit confirmation. A tool can also fail while it runs. The agent stores that error and retries once.

## Confirmation

`send` delivers the text only when `confirmed` is true. The first call sets `confirmed` to false and prints `held: send waits for confirmation`. The second call sets `confirmed` to true and prints `sent: Workshop is in Vilnius`.

## One retry

The first lookup raises `lookup timed out`. The agent stores `error: lookup timed out` in memory and tries again. The second lookup returns `The workshop is in Vilnius.`

The printed memory is:

```text
['error: lookup timed out', 'The workshop is in Vilnius.']
```

A second failure would print `retry exhausted`.

Next: [Write a transformer that reads equations](16-equation-transformer.md)
