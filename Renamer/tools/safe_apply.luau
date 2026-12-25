-- Apply a suggestion map with deterministic conflict resolution.
--
-- Usage:
--   lune run Renamer/tools/safe_apply.luau jobs.json
--
-- First tries the whole map. If the rewritten source changes the local-binding
-- graph, the new analysis tells us which original bindings collided: an
-- occurrence that used to resolve to binding A now resolves to B. We drop the
-- later-declared suggestion in that conflicting pair and retry. This avoids a
-- parse per suggestion. Every accepted output is still produced by
-- Rename.plan/applyEdits and verified by reparsing and comparing the full
-- occurrence binding-id sequence plus binding metadata. Rejected ids are
-- reported and the returned source stays valid.

local fs = require("@lune/fs")
local process = require("@lune/process")
local serde = require("@lune/serde")

local Parser = require("../../Parser/init.module")
local Bindings = require("../Bindings.module")
local Rename = require("../Rename.module")

local jobsPath = process.args[1]
if jobsPath == nil then
	print("usage: lune run Renamer/tools/safe_apply.luau jobs.json")
	process.exit(1)
end

local function emit(record)
	print(serde.encode("json", record))
end

local function bindingOrder(id: string): number
	return tonumber(string.match(id, "%d+")) or math.huge
end

local function analyzeSource(source: string)
	local parsed, ast = pcall(Parser.Parse, source, { StoreCstData = false })
	if not parsed then
		return nil, tostring(ast)
	end
	local analyzed, analysis = pcall(Bindings.analyze, ast)
	if not analyzed then
		return nil, tostring(analysis)
	end
	return analysis, nil
end

local function sameGraph(original, updated): boolean
	if #original.bindings ~= #updated.bindings or #original.occurrences ~= #updated.occurrences then
		return false
	end
	for index, binding in ipairs(original.bindings) do
		local other = updated.bindings[index]
		if
			binding.id ~= other.id
			or binding.functionDepth ~= other.functionDepth
			or binding.loopDepth ~= other.loopDepth
			or binding.isConst ~= other.isConst
			or binding.isExported ~= other.isExported
			or binding.isImplicitSelf ~= other.isImplicitSelf
		then
			return false
		end
	end
	for index, occurrence in ipairs(original.occurrences) do
		local other = updated.occurrences[index]
		-- Positions/lengths move when names change; the graph signature is the
		-- source-order binding-id sequence and declaration/reference role.
		if occurrence.bindingId ~= other.bindingId or occurrence.role ~= other.role then
			return false
		end
	end
	return true
end

local function trySuggestions(source: string, original, suggestions)
	local plan = Rename.plan(original, suggestions)
	if #plan.errors > 0 then
		return false, nil, nil, nil, table.concat(plan.errors, "; ")
	end
	local rewritten, applyError = Rename.applyEdits(source, plan.edits)
	if rewritten == nil then
		return false, nil, nil, nil, applyError or "could not apply edits"
	end
	local updated, parseError = analyzeSource(rewritten)
	if updated == nil then
		return false, nil, rewritten, nil, parseError or "rewritten source failed to parse"
	end
	if not sameGraph(original, updated) then
		return false, nil, rewritten, updated, "local-binding graph changed"
	end
	return true, nil, rewritten, updated, nil
end

local jobs = serde.decode("json", fs.readFile(jobsPath))
for _, job in ipairs(jobs) do
	local path = job.path
	local readOk, source = pcall(fs.readFile, path)
	if not readOk then
		emit({ ok = false, path = path, stage = "read", error = tostring(source) })
		continue
	end
	local original, analyzeError = analyzeSource(source)
	if original == nil then
		emit({ ok = false, path = path, stage = "parse", error = analyzeError })
		continue
	end
	local originalName: { [string]: string } = {}
	for _, binding in ipairs(original.bindings) do
		originalName[binding.id] = binding.name
	end

	local accepted: { [string]: string } = {}
	local syntacticallyInvalid = 0
	for bindingId, desired in pairs(job.suggestions or {}) do
		if type(desired) ~= "string" or not Rename.isValidName(desired) then
			syntacticallyInvalid += 1
		elseif originalName[bindingId] ~= nil and originalName[bindingId] ~= desired then
			accepted[bindingId] = desired
		end
	end

	local requestedCount = 0
	for _ in pairs(accepted) do
		requestedCount += 1
	end
	local finalSource = source
	local finalPlan = nil
	local conflictDrops = 0
	local fallbackDrops = 0
	-- Every iteration either validates or removes at least one suggestion.
	for _ = 1, requestedCount + 4 do
		local ok, _, rewritten, updated, failure = trySuggestions(source, original, accepted)
		if ok then
			finalSource = rewritten
			finalPlan = Rename.plan(original, accepted)
			break
		end
		local drop = {}
		if updated ~= nil
			and #updated.occurrences == #original.occurrences
			and #updated.bindings == #original.bindings
		then
			for index, occurrence in ipairs(original.occurrences) do
				local other = updated.occurrences[index]
				if occurrence.bindingId ~= other.bindingId then
					local left, right = occurrence.bindingId, other.bindingId
					-- Keep the earlier declaration; drop the later one's guess.
					local chosen = nil
					if accepted[left] ~= nil and accepted[right] ~= nil then
						chosen = if bindingOrder(left) >= bindingOrder(right) then left else right
					elseif accepted[left] ~= nil then
						chosen = left
					elseif accepted[right] ~= nil then
						chosen = right
					end
					if chosen ~= nil then
						drop[chosen] = true
					end
				end
			end
		end
		if next(drop) == nil then
			-- Parse failure or an unexpected graph shape: drop the
			-- highest-source-order suggestion as a safe deterministic fallback.
			local lastId = nil
			for id in pairs(accepted) do
				if lastId == nil or bindingOrder(id) > bindingOrder(lastId) then
					lastId = id
				end
			end
			if lastId == nil then
				break
			end
			drop[lastId] = true
			fallbackDrops += 1
		else
			conflictDrops += 1
		end
		for id in pairs(drop) do
			accepted[id] = nil
		end
	end
	-- If every candidate was dropped, `accepted` is empty and the loop's first
	-- try already returned the unchanged source as valid.

	local rejectedIds = {}
	local originalSuggestionIds = {}
	for id, desired in pairs(job.suggestions or {}) do
		if type(desired) == "string" and Rename.isValidName(desired)
			and originalName[id] ~= nil and originalName[id] ~= desired
		then
			originalSuggestionIds[#originalSuggestionIds + 1] = id
		end
	end
	table.sort(originalSuggestionIds, function(leftId, rightId)
		local left, right = bindingOrder(leftId), bindingOrder(rightId)
		if left ~= right then
			return left < right
		end
		return leftId < rightId
	end)
	for _, id in ipairs(originalSuggestionIds) do
		if accepted[id] == nil then
			rejectedIds[#rejectedIds + 1] = id
		end
	end
	local changes = {}
	if finalPlan ~= nil then
		changes = finalPlan.changes
	end
	local acceptedCount = 0
	for _ in pairs(accepted) do
		acceptedCount += 1
	end
	emit({
		ok = true,
		path = path,
		stage = "ok",
		source = finalSource,
		changes = changes,
		requested = requestedCount,
		acceptedCount = acceptedCount,
		rejectedIds = rejectedIds,
		syntacticallyInvalid = syntacticallyInvalid,
		conflictResolutionUsed = acceptedCount < requestedCount,
		conflictDrops = conflictDrops,
		fallbackDrops = fallbackDrops,
	})
end
