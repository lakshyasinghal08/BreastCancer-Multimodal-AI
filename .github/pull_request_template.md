## Summary
Describe what this pull request changes and why.

## Checklist
- [ ] Zero changes to `datasets/`, `outputs/splits/`, or `outputs/final_experiments/`
- [ ] No secrets, `.env` files, SQLite `.db` files, or large cache binaries (`outputs/cache/`) staged
- [ ] `python -m unittest discover -s tests -v` passes
- [ ] `python -m backend.live_server_smoke` passes
- [ ] `cd frontend && npm run build` passes cleanly
