--!strict
-- Binding discovery for the Parser AST.
--
-- The parser already resolves ExprLocal nodes to their AstLocal declaration.
-- This module turns that object graph into a stable, serializable description:
-- one entry per local binding and one source span per declaration/reference.
-- It does not decide new names or edit source; Rename.module.luau does that.

export type Occurrence = {
	bindingId: string,
	role: "declaration" | "reference",
	beginLine: number,
	beginColumn: number,
	endLine: number,
	endColumn: number,
}

export type Binding = {
	id: string,
	name: string,
	kind: "function" | "const" | "local",
	isParameter: boolean,
	isLoopVariable: boolean,
	functionDepth: number,
	loopDepth: number,
	isConst: boolean,
	isExported: boolean,
	isImplicitSelf: boolean,
	renamable: boolean,
	referenceCount: number,
	declaration: Occurrence?,
	occurrences: { Occurrence },
}

export type Analysis = {
	bindingCount: number,
	occurrenceCount: number,
	bindings: { Binding },
	occurrences: { Occurrence },
}

type AstLocation = {
	begin: { x: number, y: number },
	end_: { x: number, y: number },
}

type AstLocal = {
	name: string,
	functionDepth: number,
	loopDepth: number,
	isExported: boolean?,
	isConst: boolean?,
	location: AstLocation,
}

type MutableState = {
	astLocal: AstLocal,
	declaration: Occurrence?,
	references: { Occurrence },
	order: { number },
	isImplicitSelf: boolean,
}

local Bindings = {}

local function isAstLocal(value): boolean
	return type(value) == "table"
		and value.kind == nil
		and type(value.name) == "string"
		and type(value.functionDepth) == "number"
		and type(value.loopDepth) == "number"
		and type(value.location) == "table"
end

local function makeOccurrence(astLocal, role: string): Occurrence
	local location = astLocal.location
	return {
		bindingId = "",
		role = role :: "declaration" | "reference",
		beginLine = location.begin.x,
		beginColumn = location.begin.y,
		endLine = location.end_.x,
		endColumn = location.end_.y,
	}
end

local function positionLess(left: { number }, right: { number }): boolean
	for index = 1, #left do
		local leftValue, rightValue = left[index], right[index]
		if leftValue ~= rightValue then
			return leftValue < rightValue
		end
	end
	return false
end

local function occurrenceOrder(occurrence: Occurrence): { number }
	return {
		occurrence.beginLine,
		occurrence.beginColumn,
		occurrence.endLine,
		occurrence.endColumn,
	}
end

local function locationOrder(location): { number }
	return {
		location.begin.x,
		location.begin.y,
		location.end_.x,
		location.end_.y,
	}
end

-- Walk the AST iteratively. AstLocal tables are terminals: in particular we
-- must not follow `shadow`, which points at an enclosing binding and would
-- make an unrelated declaration look like an occurrence of the outer one.
function Bindings.analyze(root): Analysis
	local states: { MutableState } = {}
	local stateByLocal = {}
	local implicitSelf = {}
	local kindByLocal = {}
	local parameterByLocal = {}
	local loopByLocal = {}
	local seenNodes = {}
	local stack = { root }

	local function stateFor(astLocal): MutableState
		local existing = stateByLocal[astLocal]
		if existing then
			return existing
		end
		local created: MutableState = {
			astLocal = astLocal,
			declaration = nil,
			references = {},
			order = locationOrder(astLocal.location),
			isImplicitSelf = false,
		}
		stateByLocal[astLocal] = created
		states[#states + 1] = created
		return created
	end

	while #stack > 0 do
		local value = table.remove(stack)
		if type(value) ~= "table" then
			continue
		end

		if value.kind == "ExprLocal" then
			-- This is the parser's resolved link from a use to its binding.
			-- Its `local` field is a back-reference, not another occurrence.
			local astLocal = value["local"]
			if astLocal ~= nil then
				local state = stateFor(astLocal)
				state.references[#state.references + 1] = makeOccurrence(value, "reference")
			end
			continue
		end

		if isAstLocal(value) then
			local state = stateFor(value)
			-- A method's implicit `self` has no source token to rewrite. Its
			-- parser location spans the function header, not an identifier.
			if not implicitSelf[value] and state.declaration == nil then
				state.declaration = makeOccurrence(value, "declaration")
				state.order = locationOrder(value.location)
			end
			continue
		end

		if type(value.kind) ~= "string" or seenNodes[value] then
			-- A plain array/container of AST nodes, or already-visited node.
			if type(value.kind) ~= "string" then
				for _, child in value do
					if type(child) == "table" then
						stack[#stack + 1] = child
					end
				end
			end
			continue
		end
		seenNodes[value] = true

		if value.kind == "StatLocal" then
			for index, var in value.vars or {} do
				local initial = (value.values or {})[index]
				local kind = if value.isConst == true then "const" else "local"
				if initial ~= nil and initial.kind == "ExprFunction" then
					-- `local handler = function() end` is a function binding, not a plain local.
					kind = "function"
				end
				kindByLocal[var] = kind
			end
		elseif value.kind == "StatLocalFunction" then
			if value.name ~= nil then
				kindByLocal[value.name] = "function"
			end
		elseif value.kind == "StatFor" then
			loopByLocal[value.var] = true
		elseif value.kind == "StatForIn" then
			for _, var in value.vars or {} do
				loopByLocal[var] = true
			end
		elseif value.kind == "ExprFunction" then
			for _, arg in value.args or {} do
				parameterByLocal[arg] = true
			end
		end

		if value.kind == "ExprFunction" and value.self ~= nil then
			implicitSelf[value.self] = true
			stateFor(value.self)
		end

		for key, child in value do
			if
				type(key) == "string"
				and key ~= "location"
				and key ~= "cstNode"
				and key ~= "local"
				and type(child) == "table"
			then
				stack[#stack + 1] = child
			end
		end
	end

	-- Assign ids by source order so they are stable across runs on the same AST.
	table.sort(states, function(left, right)
		if positionLess(left.order, right.order) then
			return true
		end
		if positionLess(right.order, left.order) then
			return false
		end
		return left.astLocal.name < right.astLocal.name
	end)

	local bindings: { Binding } = table.create(#states)
	local allOccurrences: { Occurrence } = {}

	for index, state in states do
		local id = "l" .. tostring(index)
		state.isImplicitSelf = implicitSelf[state.astLocal] == true

		local occurrences: { Occurrence } = {}
		if state.declaration ~= nil then
			local declaration = state.declaration
			declaration.bindingId = id
			occurrences[#occurrences + 1] = declaration
			allOccurrences[#allOccurrences + 1] = declaration
		end
		for _, reference in state.references do
			reference.bindingId = id
			occurrences[#occurrences + 1] = reference
			allOccurrences[#allOccurrences + 1] = reference
		end
		table.sort(occurrences, function(left, right)
			return positionLess(occurrenceOrder(left), occurrenceOrder(right))
		end)

		local astLocal = state.astLocal
		local isExported = astLocal.isExported == true
		local isConst = astLocal.isConst == true
		bindings[index] = {
			id = id,
			name = astLocal.name,
			kind = (kindByLocal[astLocal] or "local") :: "function" | "const" | "local",
			isParameter = parameterByLocal[astLocal] == true,
			isLoopVariable = loopByLocal[astLocal] == true,
			functionDepth = astLocal.functionDepth,
			loopDepth = astLocal.loopDepth,
			isConst = isConst,
			isExported = isExported,
			isImplicitSelf = state.isImplicitSelf,
			-- Exported bindings are visible outside this chunk. Until the product
			-- decides how to preserve that API, do not rename them.
			renamable = not state.isImplicitSelf and not isExported,
			referenceCount = #state.references,
			declaration = state.declaration,
			occurrences = occurrences,
		}
	end

	table.sort(allOccurrences, function(left, right)
		return positionLess(occurrenceOrder(left), occurrenceOrder(right))
	end)

	return {
		bindingCount = #bindings,
		occurrenceCount = #allOccurrences,
		bindings = bindings,
		occurrences = allOccurrences,
	}
end

return Bindings

