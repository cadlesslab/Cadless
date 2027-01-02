# Catalog CLI — reading what was authored elsewhere

`python -m cadless.catalog <command>` operates on catalog content under
`CADLESS_CATALOG_ROOT` (default `./catalog`, one subdir per domain:
`house-catalog/`, `mech-catalog/`, `furniture-catalog/`, `fixture-catalog/`).
The bundled catalog is committed there so the tool works on a fresh clone;
point `CADLESS_CATALOG_ROOT` elsewhere to read your own content.

| Command | What it does |
|---|---|
| `load`, `reload` | Read item directories and write them into the live database; a manifest naming a path outside its item is refused |
| `clear` | Remove loaded items from that database |
| `import` | Import a `.cls` (format 1, or a format-2 closure opened as one item) into the shared catalog, as the app's import route does |
| `remove --id ID` | Take a received item of the shared catalog off this machine, whoever placed it; a bundled item is refused |
| `list` | Show which discovered items are loaded |

**Authoring is not here.** Turning source material into a catalog item —
parsing floor plans or CAD records, generating step code, executing it into
baked artifacts, scoring the result — runs in a private pipeline. This tool
consumes what that produces. The catalog root is bind-mounted into the docker
containers read-only (`docker-compose.yml` mounts it with `:ro`), and nothing
here writes to it.

One writer does run container-side, and it does not contradict that — it writes
to the data volume the api owns, never to the `:ro` mount:

- `POST /packages/import` takes a received `.cls` into the catalog, as a job
  that `GET /packages/import/{id}` reads, under
  `$CADLESS_DATA_DIR/imported-catalog/`, or, for a principal a build serving
  several people names, under their own folder in
  `$CADLESS_DATA_DIR/imported-by-principal/`. What a user receives is their own
  data and lands with the rest of it.

Loading the bundled mechanical catalog into a running stack:

```bash
docker exec cadless-api-1 python -m cadless.catalog load --all \
  --catalog-dir /catalog/mech-catalog
```

An item whose manifest it refuses is named with the reason, the others load
all the same, and the command then exits 1. Any other failure stops the run.
