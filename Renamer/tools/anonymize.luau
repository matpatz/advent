-- Produce benchmark-style anonymized source and binding-level labels.
--
-- Usage (from the repository root):
--   lune run Renamer/tools/anonymize.luau path/to/a.lua [more-files ...]
--
-- One JSON record per input path. Every renamable local gets a unique
-- v0/v1/... placeholder that does not occur anywhere in the original source
-- (including comments and strings, conservatively). The rewrite is performed
-- with Rename.apply, so parsing and local-binding-graph validation happen
-- before a record is marked ok. Source is never executed.

local fs = require("@lune/fs")
local process = require("@lune/process")
local serde = require("@lune/serde")

local Parser = require("../../Parser/init.module")
local Bindings = require("../Bindings.module")
local Rename = require("../Rename.module")

local paths = process.args
if #paths == 0 then
	print("usage: lune run Renamer/tools/anonymize.luau FILE [FILE ...]")
	process.exit(1)
end

local function fail(path: string, stage: string, message: string)
	print(serde.encode("json", { ok = false, path = path, stage = stage, error = message }))
end

for _, path in ipairs(paths) do
	local readOk, source = pcall(fs.readFile, path)
	if not readOk then
		fail(path, "read", tostring(source))
		continue
	end
	local parsed, ast = pcall(Parser.Parse, source, { StoreCstData = false })
	if not parsed then
		fail(path, "parse", tostring(ast))
		continue
	end
	local analyzed, analysis = pcall(Bindings.analyze, ast)
	if not analyzed then
		fail(path, "analyze", tostring(analysis))
		continue
	end

	-- Being conservative and including comments/strings means a placeholder
	-- cannot accidentally collide with a field, global, string, or comment text.
	local used: { [string]: boolean } = {}
	for word in string.gmatch(source, "[A-Za-z_][A-Za-z0-9_]*") do
		used[word] = true
	end

	local suggestions: { [string]: string } = {}
	local mappings = {}
	local nextIndex = 0
	for _, binding in ipairs(analysis.bindings) do
		local entry = {
			bindingId = binding.id,
			original = binding.name,
			renamable = binding.renamable,
			functionDepth = binding.functionDepth,
			loopDepth = binding.loopDepth,
			isConst = binding.isConst,
			referenceCount = binding.referenceCount,
		}
		if binding.renamable then
			local placeholder
			repeat
				placeholder = "v" .. tostring(nextIndex)
				nextIndex += 1
			until not used[placeholder]
			used[placeholder] = true
			suggestions[binding.id] = placeholder
			entry.placeholder = placeholder
		end
		mappings[#mappings + 1] = entry
	end

	local result = Rename.apply(source, analysis, suggestions)
	if not result.ok then
		fail(path, result.stage or "rename", result.error or "rename validation failed")
		continue
	end

	print(serde.encode("json", {
		ok = true,
		path = path,
		source = result.source,
		mappings = mappings,
	}))
end
