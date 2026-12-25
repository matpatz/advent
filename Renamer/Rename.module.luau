--!strict
-- Apply checked model suggestions to source and prove that the local-binding
-- graph survived. The validator catches parse failures, new/changed name
-- resolution, accidental global capture, and unrequested local references.

local Parser = require("../Parser/init.module")
local Bindings = require("./Bindings.module")

type Analysis = Bindings.Analysis

export type Edit = {
	bindingId: string,
	beginLine: number,
	beginColumn: number,
	endLine: number,
	endColumn: number,
	original: string,
	replacement: string,
}

export type Change = {
	bindingId: string,
	from: string,
	to: string,
}

export type Plan = {
	edits: { Edit },
	changes: { Change },
	errors: { string },
}

export type RenameResult = {
	ok: boolean,
	source: string,
	stage: string?,
	error: string?,
	plan: Plan?,
	analysis: Analysis?,
}

local Rename = {}

local RESERVED: { [string]: boolean } = {
	["and"] = true,
	["break"] = true,
	["do"] = true,
	["else"] = true,
	["elseif"] = true,
	["end"] = true,
	["false"] = true,
	["for"] = true,
	["function"] = true,
	["if"] = true,
	["in"] = true,
	["local"] = true,
	["nil"] = true,
	["not"] = true,
	["or"] = true,
	["repeat"] = true,
	["return"] = true,
	["then"] = true,
	["true"] = true,
	["until"] = true,
	["while"] = true,
	["continue"] = true,
	["export"] = true,
	["type"] = true,
}

function Rename.isValidName(name): boolean
	if type(name) ~= "string" or #name == 0 or #name > 255 then
		return false
	end
	if RESERVED[name] then
		return false
	end
	return string.match(name, "^[A-Za-z_][A-Za-z0-9_]*$") ~= nil
end

-- Convert a suggestion map (binding id -> desired name) into concrete byte
-- edits. Bindings without a suggestion stay untouched.
function Rename.plan(analysis: Analysis, suggestions: { [string]: string }): Plan
	local plan: Plan = { edits = {}, changes = {}, errors = {} }
	local known: { [string]: boolean } = {}

	for _, binding in analysis.bindings do
		known[binding.id] = true
		local desired = suggestions[binding.id]
		if desired == nil then
			continue
		end
		if not binding.renamable then
			table.insert(plan.errors, string.format("%s (%s) is not renamable", binding.id, binding.name))
			continue
		end
		if not Rename.isValidName(desired) then
			table.insert(plan.errors, string.format("%s -> %s is not a valid Luau identifier", binding.id, tostring(desired)))
			continue
		end
		if desired == binding.name then
			continue
		end

		table.insert(plan.changes, { bindingId = binding.id, from = binding.name, to = desired })
		for _, occurrence in binding.occurrences do
			table.insert(plan.edits, {
				bindingId = binding.id,
				beginLine = occurrence.beginLine,
				beginColumn = occurrence.beginColumn,
				endLine = occurrence.endLine,
				endColumn = occurrence.endColumn,
				original = binding.name,
				replacement = desired,
			})
		end
	end

	for id in suggestions do
		if not known[id] then
			table.insert(plan.errors, string.format("unknown binding id %s", tostring(id)))
		end
	end

	table.sort(plan.edits, function(left, right)
		if left.beginLine ~= right.beginLine then
			return left.beginLine < right.beginLine
		end
		if left.beginColumn ~= right.beginColumn then
			return left.beginColumn < right.beginColumn
		end
		return left.endColumn < right.endColumn
	end)
	return plan
end

local function lineStarts(source: string): { number }
	-- 1-based byte position where each newline-delimited line starts.
	local starts = { 1 }
	local position = 1
	while true do
		local newline = string.find(source, "\n", position, true)
		if newline == nil then
			break
		end
		starts[#starts + 1] = newline + 1
		position = newline + 1
	end
	return starts
end

local function positionToOffset(starts: { number }, line: number, column: number, sourceSize: number): number?
	local start = starts[line + 1]
	if start == nil then
		return nil
	end
	local offset = start - 1 + column
	if offset < 0 or offset > sourceSize then
		return nil
	end
	return offset
end

-- Apply non-overlapping byte edits. Lines/columns are zero-based and measured
-- in bytes, exactly as the Luau parser reports them. No newline/format edits
-- are made, so CRLF and multibyte text elsewhere in the file are preserved.
function Rename.applyEdits(source: string, edits: { Edit }): (string?, string?)
	local starts = lineStarts(source)
	local sorted = table.clone(edits)
	table.sort(sorted, function(left, right)
		if left.beginLine ~= right.beginLine then
			return left.beginLine < right.beginLine
		end
		return left.beginColumn < right.beginColumn
	end)

	local previousEnd = 0
	local beginOffsets: { number } = table.create(#sorted)
	local endOffsets: { number } = table.create(#sorted)
	for _, edit in sorted do
		local beginOffset = positionToOffset(starts, edit.beginLine, edit.beginColumn, #source)
		local endOffset = positionToOffset(starts, edit.endLine, edit.endColumn, #source)
		if beginOffset == nil or endOffset == nil then
			return nil, string.format("%s: source position is out of bounds", edit.bindingId)
		end
		if endOffset < beginOffset then
			return nil, string.format("%s: edit ends before it starts", edit.bindingId)
		end
		if beginOffset < previousEnd then
			return nil, string.format("%s: overlapping edits", edit.bindingId)
		end
		if string.sub(source, beginOffset + 1, endOffset) ~= edit.original then
			return nil, string.format("%s: source at edit does not match %q", edit.bindingId, edit.original)
		end
		beginOffsets[#beginOffsets + 1] = beginOffset
		endOffsets[#endOffsets + 1] = endOffset
		previousEnd = endOffset
	end

	-- Build all output pieces and concatenate once. Repeatedly concatenating the
	-- growing source is quadratic and exhausted memory on large scripts with
	-- tens of thousands of occurrences.
	local pieces: { string } = table.create(#sorted * 2 + 1)
	local cursor = 1 -- 1-based inclusive start of the next untouched source slice
	for index, edit in sorted do
		-- Offsets are zero-based and half-open; string.sub is 1-based inclusive.
		local beginOffset = beginOffsets[index]
		local endOffset = endOffsets[index]
		pieces[#pieces + 1] = string.sub(source, cursor, beginOffset)
		pieces[#pieces + 1] = edit.replacement
		cursor = endOffset + 1
	end
	pieces[#pieces + 1] = string.sub(source, cursor)
	return table.concat(pieces), nil
end

-- Serialize only the identity structure, not names or source offsets. Binding
-- ids are assigned in source order, so an equivalent binding graph yields the
-- same signature even when token lengths and absolute positions change.
local function graphSignature(analysis: Analysis): string
	local parts: { string } = {}
	for _, binding in analysis.bindings do
		parts[#parts + 1] = string.format(
			"%s:%d:%d:%s:%s:%s",
			binding.id,
			binding.functionDepth,
			binding.loopDepth,
			tostring(binding.isConst),
			tostring(binding.isExported),
			tostring(binding.isImplicitSelf)
		)
	end
	for _, occurrence in analysis.occurrences do
		parts[#parts + 1] = occurrence.bindingId .. (if occurrence.role == "declaration" then "D" else "R")
	end
	return table.concat(parts, "|")
end

-- Bindings and rename validation only need AST source locations. The full CST
-- is much larger and can exhaust memory on large generated/obfuscated scripts
-- (hardluau's roblox files exposed this at ~188 KB and up).
local PARSE_OPTIONS = { StoreCstData = false }

local function parseAnalysis(source: string): (Analysis?, string?)
	local parsed, ast = pcall(Parser.Parse, source, PARSE_OPTIONS)
	if not parsed then
		return nil, tostring(ast)
	end
	local analyzed, analysis = pcall(Bindings.analyze, ast)
	if not analyzed then
		return nil, tostring(analysis)
	end
	return analysis, nil
end

-- Use this when you already have an Analysis for `source` (for example, a worker
-- that just parsed it). It avoids holding a second copy of the AST/analysis in
-- memory, which matters for large scripts and short-lived edge processes.
function Rename.apply(source: string, analysis: Analysis, suggestions: { [string]: string }): RenameResult
	local plan = Rename.plan(analysis, suggestions)
	if #plan.errors > 0 then
		return {
			ok = false,
			source = source,
			stage = "plan",
			error = table.concat(plan.errors, "\n"),
			plan = plan,
			analysis = analysis,
		}
	end

	local rewritten, applyError = Rename.applyEdits(source, plan.edits)
	if rewritten == nil or applyError ~= nil then
		return {
			ok = false,
			source = source,
			stage = "apply",
			error = applyError or "could not apply edits",
			plan = plan,
			analysis = analysis,
		}
	end
	if rewritten == source then
		return { ok = true, source = source, plan = plan, analysis = analysis }
	end

	local newAnalysis, parseError = parseAnalysis(rewritten)
	if newAnalysis == nil then
		return {
			ok = false,
			source = source,
			stage = "reparse",
			error = parseError or "renamed source did not parse",
			plan = plan,
			analysis = analysis,
		}
	end

	if graphSignature(analysis) ~= graphSignature(newAnalysis) then
		return {
			ok = false,
			source = source,
			stage = "validate",
			error = "renamed source changed the local-binding graph (name collision or capture)",
			plan = plan,
			analysis = analysis,
		}
	end

	return { ok = true, source = rewritten, plan = plan, analysis = analysis }
end

function Rename.rename(source: string, suggestions: { [string]: string }): RenameResult
	local analysis, parseError = parseAnalysis(source)
	if analysis == nil then
		return { ok = false, source = source, stage = "parse", error = parseError or "source did not parse" }
	end
	return Rename.apply(source, analysis, suggestions)
end

return Rename
