# faceless-skill

## Reusable Stickman video workflow

The workflow in [`.github/workflows/reusable-stickman-video.yml`](./.github/workflows/reusable-stickman-video.yml)
can be run manually in this repository or called from another repository. It installs the Stickman files extracted
from `faceless-videos-skill-v2.zip`, generates narration and shots through OpenRouter using the free
`google/gemma-4-31b-it:free` model by default, renders the requested aspect ratio(s), and uploads the rendered
videos and project files as a workflow artifact.

Add `OPENROUTER_API_KEY` as a repository or organization Actions secret. A caller workflow can invoke it like this:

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
      OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
```

Without an OpenRouter key, provide both `script_path` and `shots_path` inputs, relative to the caller repository.
Workflow inputs also configure the narrator, duration, free model, visual review, repair rounds, render workers,
and whether to render the included example as a sanity check. Model IDs must end in `:free`; the default supports
both code generation and the optional contact-sheet review.

The extracted engine and its local dependencies are in [`faceless-videos/`](./faceless-videos/). Refer to its
`README.md` and `LICENSES.md` for engine usage and licensing details.