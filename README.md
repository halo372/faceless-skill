# faceless-skill

## Reusable Stickman video workflow

The workflow in [`.github/workflows/reusable-stickman-video.yml`](./.github/workflows/reusable-stickman-video.yml)
can be run manually in this repository or called from another repository. It installs the Stickman files extracted
from `faceless-videos-skill-v2.zip`, generates narration and shots through OmniRoute when configured, with
OpenRouter as fallback (or as the primary provider if OmniRoute is not configured). OpenRouter uses the free
`google/gemma-4-31b-it:free` model by default. The workflow renders the requested aspect ratio(s), uploads the
rendered MP4 file(s), and uploads a separate generation-progress artifact with the discovered OpenRouter model list
and generation checkpoints. If the preferred model is rate-limited or unavailable, the script tries eligible free
chat models in sequence, pacing requests and honoring `Retry-After` on rate limits. Truncated text is checkpointed
and supplied to the next model as continuation context. Visual-review fallbacks are restricted to models that accept
image input.

When `OMNI_ROUTER_API` is configured, the script tries OmniRouters first using `auto/best-free` by default
(`https://omnirouters.com/v1`), then falls back to OpenRouter if the request fails or is truncated. Override the
model with the `OMNI_ROUTER_MODEL` Actions variable, or set `OMNI_ROUTER_BASE_URL` to use a different compatible
endpoint.

Add `OMNI_ROUTER_API` and/or `OPENROUTER_API_KEY` as repository or organization Actions secrets. Optionally set
`OMNI_ROUTER_MODEL` as an Actions repository or organization variable to override `auto/best-free`. A caller workflow can invoke it like this:

```yaml
name: Make Stickman video
on:
  workflow_dispatch:
jobs:
  render:
    uses: halo372/faceless-skill/.github/workflows/reusable-stickman-video.yml@main
    with:
      topic: What if the power went out for a week?
      project_name: blackout-week
      aspects: both
    secrets:
      OMNI_ROUTER_API: ${{ secrets.OMNI_ROUTER_API }}
      OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
```

Without either API key, provide both `script_path` and `shots_path` inputs, relative to the caller repository.
Workflow inputs also configure the narrator, duration, preferred free model, visual review, repair rounds, render workers,
and whether to render the included example as a sanity check. Model IDs must end in `:free`; the default supports
both code generation and the optional contact-sheet review. GitHub Actions input choices are static, so available
free models are discovered at runtime rather than populated in a dropdown.

The extracted engine and its local dependencies are in [`faceless-videos/`](./faceless-videos/). Refer to its
`README.md` and `LICENSES.md` for engine usage and licensing details.