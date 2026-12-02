# configs/: favourites of the settings page

`python benchmark.py --ui` saves favourites here as `configs/<name>.env`. A favourite holds only the settings that
differ from the shipped `.env.example` (each with the shipped value at the time, `# shipped: x`), never tokens or
keys. On the first visit the page saves your current `.env` as `main`.

Loading a favourite on the settings page starts from this version's `.env.example` and puts the favourite on top:
renamed settings follow along, settings that no longer exist are listed, and where both the shipped value and your
favourite changed a setting, the page asks which to keep. Nothing is written to `.env` until you press **Save**.

The files are plain text: you can copy them between machines or keep them in your own notes. `*.env` in this folder
is git-ignored.
