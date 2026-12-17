# Publishing the SVS documentation

GitHub Pages publishes this branch, `gh-pages`, to the [SVS documentation site](https://intel.github.io/ScalableVectorSearch/).

After copying a fresh Sphinx HTML build into this branch, install [Pandoc](https://pandoc.org/installing.html) 3.1.3 and run the following commands from the site root.

```sh
python3 -m pip install beautifulsoup4==4.15.0
python3 .github/scripts/export_markdown.py .
```

Commit the HTML, its Markdown counterparts, and any changes to [llms.txt](llms.txt) in the same publication PR. The exporter adds discovery links to every HTML page and checks that every entry in the index resolves to a generated Markdown page. Update the index when a listed page moves or is removed. The [llms.txt proposal](https://llmstxt.org/) describes the index format.

When preparing the next Sphinx build, carry forward the compression decision guide and figure alt text in [the source excerpts](./_sources/). The Markdown export uses the rendered HTML for API signatures, examples, and other generated content.
