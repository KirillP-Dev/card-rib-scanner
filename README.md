# Card rib scanner

Textured foil Magic: The Gathering cards have fine raised ribs, like a fingerprint. This script finds out which way they run.

It compares two pictures of the same card, one with ribs and one without. Fine lines that only the first has are ribs. The result is a small picture with the direction and depth of the ribs. [Foild](https://github.com/KirillP-Dev/Foild) uses these to draw the foil.

## Use

```
pip install -r requirements.txt
python trace_ribs.py ribbed.png plain.png --check check.jpg
```

Both pictures have to be cropped the same way. The result is saved as `ribs.png`, and `--check` saves the first picture with the directions drawn on it.

- `--spacing 5`: the pixels between two ribs, for anything other than a whole Magic card
- `--smooth-character`: leaves out the character, for cards that only have ribs behind it
- `--art 0 0 745 600`: where to look for the character

## License

Made by [KirillP-Dev](https://github.com/KirillP-Dev), under the [MIT License](LICENSE): do whatever you want with it, as long as you keep my name and the license with it. That doesn't cover the names and artwork of Wizards of the Coast, who have nothing to do with this tool.
