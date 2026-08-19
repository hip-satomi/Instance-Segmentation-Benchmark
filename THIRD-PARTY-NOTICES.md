# Third-party notices

This repository's own code is MIT-licensed (see `LICENSE`). It additionally vendors source
files from the project listed below, and evaluates third-party model weights that are
downloaded from their original distributors rather than redistributed here. See the
"Credits and third-party code" section of the README for the weight licences and the
citations each upstream asks for.

## microbeSEG — MIT License

Upstream: <https://github.com/hip-satomi/microbeSEG>

Files vendored into this repository, byte-identical to upstream apart from an added
attribution header:

```
pipeline/models/utils/unets.py           <- upstream src/utils/unets.py
pipeline/models/utils/utils.py           <- upstream src/utils/utils.py
pipeline/models/utils/postprocessing.py  <- upstream src/inference/postprocessing.py
```

Full licence text as published by the upstream project:

```
Copyright 2022 Tim Scherr <tim.scherr@kit.edu>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
