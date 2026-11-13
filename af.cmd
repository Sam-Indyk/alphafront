@echo off
rem Runs a TypeScript file from this repo against the pinned OpenFront engine.
rem   af env\src\bench.ts --shape ranked --map africa --seats 5
rem   af --test env\test\env.test.ts
rem Uses the project-local Node in .tools if present, otherwise the one on PATH.
setlocal
set "ROOT=%~dp0"
set "NODE=%ROOT%.tools\node\node.exe"
if not exist "%NODE%" set "NODE=node"
"%NODE%" "%ROOT%openfront\node_modules\tsx\dist\cli.mjs" --tsconfig "%ROOT%env\tsconfig.json" %*
