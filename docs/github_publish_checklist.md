# GitHub Publish Checklist

Use this checklist before publishing the project repository.

- Confirm `.env` and other secret-bearing files are ignored.
- Confirm `.env.example` contains placeholders only.
- Run `pytest` and record skipped contract tests separately from failures.
- Run backend and frontend build or smoke commands after those lanes land.
- Check that `sample_data/` contains only synthetic fixtures and no private PDFs.
- Review the README local setup commands against the final backend/frontend entry points.
- Initialize Git if needed, commit intentional files only, and avoid committing `.idea/`.
- Create the GitHub repository as public only after the secret and fixture review is complete.
- Push the default branch and verify the README renders correctly on GitHub.
