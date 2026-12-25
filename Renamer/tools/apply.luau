-- Apply suggestion maps through the validated rename path.
--
-- Usage (from the repository root):
--   lune run Renamer/tools/apply.luau jobs.json
--
-- jobs.json is an array of { path = string, suggestions = { [bindingId] = name } }.
-- Prints one JSON record per job. Source edits only happen inside Rename.apply;
-- a changed local-binding graph is reported as ok=false and the original source
-- is returned unchanged.

local fs = require("@lune/fs")
local process = require("@lune/process")
local serde = require("@lune/serde")

local Parser = require("../../Parser/init.module")
local Bindings = require("../Bindings.module")
local Rename = require("../Rename.module")

local jobsPath = process.args[1]
if jobsPath == nil then
	print("usage: lune run Renamer/tools/apply.luau jobs.json")
	process.exit(1)
end

local jobs = serde.decode("json", fs.readFile(jobsPath))
for _, job in ipairs(jobs) do
	local path = job.path
	local readOk, source = pcall(fs.readFile, path)
	if not readOk then
		print(serde.encode("json", {
			ok = false,
			path = path,
			stage = "read",
			error = tostring(source),
		}))
		continue
	end
	local parsed, ast = pcall(Parser.Parse, source, { StoreCstData = false })
	if not parsed then
		print(serde.encode("json", { ok = false, path = path, stage = "parse", error = tostring(ast) }))
		continue
	end
	local analyzed, analysis = pcall(Bindings.analyze, ast)
	if not analyzed then
		print(serde.encode("json", { ok = false, path = path, stage = "analyze", error = tostring(analysis) }))
		continue
	end
	local result = Rename.apply(source, analysis, job.suggestions or {})
	local record = {
		ok = result.ok,
		path = path,
		stage = result.stage or "ok",
		error = result.error,
		source = result.source,
	}
	if result.ok and result.plan ~= nil then
		record.changes = result.plan.changes
		record.errorCount = #result.plan.errors
	end
	print(serde.encode("json", record))
end
