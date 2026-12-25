-- Emit binding analysis as JSON, one object per input file.
--
-- Usage (from the repository root):
--   lune run Renamer/tools/describe.luau path/to/file.lua [more-files ...]
--
-- Parse failures are reported as {"ok":false,...} records instead of aborting a
-- batch. Source is parsed as data only; nothing from it is executed.

local fs = require("@lune/fs")
local process = require("@lune/process")
local serde = require("@lune/serde")

local Parser = require("../../Parser/init.module")
local Bindings = require("../Bindings.module")

local paths = process.args
if #paths == 0 then
	print("usage: lune run Renamer/tools/describe.luau FILE [FILE ...]")
	process.exit(1)
end

for _, path in paths do
	local payload
	local readOk, source = pcall(fs.readFile, path)
	if not readOk then
		payload = { ok = false, path = path, stage = "read", error = tostring(source) }
	else
		local parsed, ast = pcall(Parser.Parse, source, { StoreCstData = false })
		if not parsed then
			payload = { ok = false, path = path, stage = "parse", error = tostring(ast) }
		else
			local analyzed, analysis = pcall(Bindings.analyze, ast)
			if not analyzed then
				payload = { ok = false, path = path, stage = "analyze", error = tostring(analysis) }
			else
				payload = { ok = true, path = path, analysis = analysis }
			end
		end
	end
	print(serde.encode("json", payload))
end

