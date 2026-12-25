-- Run with: lune run Renamer/tests/run.luau
-- Uses the real parser and binding analyzer; no standard Luau test package is needed.

local Parser = require("../../Parser/init.module")
local Bindings = require("../Bindings.module")
local Rename = require("../Rename.module")

local passed, failed = 0, 0

local function test(name: string, body: () -> ())
	local ok, err = pcall(body)
	if ok then
		passed += 1
		print("ok - " .. name)
	else
		failed += 1
		print("FAIL - " .. name .. ": " .. tostring(err))
	end
end

local function analyze(source: string)
	return Bindings.analyze(Parser.Parse(source))
end

local function bindingNamed(analysis, name: string)
	for _, binding in analysis.bindings do
		if binding.name == name then
			return binding
		end
	end
	error("no binding named " .. name)
end

test("simple binding: all references change, strings/comments do not", function()
	local source = "local v0 = 1\nprint(v0) -- v0\nprint(\"v0\")\n"
	local analysis = analyze(source)
	assert(analysis.bindingCount == 1)
	local binding = analysis.bindings[1]
	assert(binding.id == "l1")
	assert(binding.name == "v0")
	assert(binding.referenceCount == 1)
	assert(#binding.occurrences == 2)
	assert(binding.occurrences[1].role == "declaration")
	assert(binding.occurrences[2].role == "reference")

	local result = Rename.rename(source, { l1 = "count" })
	assert(result.ok, result.error)
	assert(result.source == "local count = 1\nprint(count) -- v0\nprint(\"v0\")\n", result.source)
end)

test("shadowing resolves to the right binding", function()
	local source = "local v0 = 1\ndo\n\tlocal v1 = v0\n\tprint(v1)\nend\nprint(v0)\n"
	local analysis = analyze(source)
	assert(analysis.bindingCount == 2)
	local outer = analysis.bindings[1]
	local inner = analysis.bindings[2]
	assert(outer.name == "v0" and outer.referenceCount == 2)
	assert(inner.name == "v1" and inner.referenceCount == 1)

	local result = Rename.rename(source, { l1 = "outer", l2 = "inner" })
	assert(result.ok, result.error)
	assert(result.source == "local outer = 1\ndo\n\tlocal inner = outer\n\tprint(inner)\nend\nprint(outer)\n", result.source)
end)

test("parameters, numeric for, and captured upvalue", function()
	local source = "local function f(v0)\n\tlocal v1 = 0\n\tfor v2 = 1, v0 do\n\t\tv1 += v2\n\tend\n\treturn function() return v1 end\nend\n"
	local analysis = analyze(source)
	assert(analysis.bindingCount == 4)
	for _, name in { "f", "v0", "v1", "v2" } do
		assert(bindingNamed(analysis, name) ~= nil)
	end
	local result = Rename.rename(source, { l1 = "sum", l2 = "limit", l3 = "total", l4 = "i" })
	assert(result.ok, result.error)
	assert(result.source == "local function sum(limit)\n\tlocal total = 0\n\tfor i = 1, limit do\n\t\ttotal += i\n\tend\n\treturn function() return total end\nend\n", result.source)
end)

test("implicit self has no declaration token and is protected", function()
	local source = "local t = {}\nfunction t:m(v0)\n\treturn self, v0\nend\n"
	local analysis = analyze(source)
	local selfBinding, valueBinding
	for _, binding in analysis.bindings do
		if binding.isImplicitSelf then
			selfBinding = binding
		elseif binding.name == "v0" then
			valueBinding = binding
		end
	end
	assert(selfBinding ~= nil, "implicit self was not found")
	assert(valueBinding ~= nil, "parameter was not found")
	assert(selfBinding.declaration == nil)
	assert(selfBinding.referenceCount == 1)
	assert(not selfBinding.renamable)

	local blocked = Rename.rename(source, { [selfBinding.id] = "this" })
	assert(not blocked.ok and blocked.stage == "plan", tostring(blocked.error))
	assert(blocked.source == source)

	local allowed = Rename.rename(source, { [valueBinding.id] = "value" })
	assert(allowed.ok, allowed.error)
	assert(string.find(allowed.source, "return self, value", 1, true) ~= nil, allowed.source)
end)

test("invalid identifiers are rejected before editing", function()
	for _, name in { "for", "1bad", "has space", "", "a-b", "é", "continue" } do
		local source = "local v0 = 1\nreturn v0\n"
		local result = Rename.rename(source, { l1 = name })
		assert(not result.ok, "accepted invalid name: " .. name)
		assert(result.stage == "plan", tostring(result.stage))
		assert(result.source == source)
	end
	assert(Rename.isValidName("speed"))
	assert(Rename.isValidName("_index2"))
	assert(not Rename.isValidName(nil))
end)

test("same-scope collision changes resolution and is rejected", function()
	local source = "local v0 = 1\nlocal v1 = 2\nprint(v0, v1)\n"
	local result = Rename.rename(source, { l1 = "x", l2 = "x" })
	assert(not result.ok, "collision was accepted")
	assert(result.stage == "validate", tostring(result.stage))
	assert(result.source == source)
end)

test("capturing a global reference is rejected", function()
	local source = "local v0 = 1\nprint(v0)\n"
	local result = Rename.rename(source, { l1 = "print" })
	assert(not result.ok, "global capture was accepted")
	assert(result.stage == "validate", tostring(result.stage))
	assert(result.source == source)
end)

test("the same name is allowed in disjoint scopes", function()
	local source = "local function a(v0)\n\treturn v0\nend\nlocal function b(v1)\n\treturn v1\nend\n"
	local analysis = analyze(source)
	local first = bindingNamed(analysis, "v0")
	local second = bindingNamed(analysis, "v1")
	local result = Rename.rename(source, { [first.id] = "x", [second.id] = "x" })
	assert(result.ok, result.error)
	assert(result.source == "local function a(x)\n\treturn x\nend\nlocal function b(x)\n\treturn x\nend\n", result.source)
end)

test("UTF-8 text and CRLF endings are preserved byte-for-byte", function()
	local source = "local v0 = 1\r\nprint(\"héllo 😀\", v0) -- é\r\n"
	local result = Rename.rename(source, { l1 = "nombre" })
	assert(result.ok, result.error)
	assert(result.source == "local nombre = 1\r\nprint(\"héllo 😀\", nombre) -- é\r\n", result.source)
end)

test("recursive local function and its captured parameter", function()
	local source = "local function v0(n)\n\tif n <= 1 then return 1 end\n\treturn n * v0(n - 1)\nend\nprint(v0(5))\n"
	local result = Rename.rename(source, { l1 = "fact", l2 = "value" })
	assert(result.ok, result.error)
	assert(
		result.source
			== "local function fact(value)\n\tif value <= 1 then return 1 end\n\treturn value * fact(value - 1)\nend\nprint(fact(5))\n",
		result.source
	)
end)

test("interpolated string expressions and typeof references are included", function()
	local source = "local v0 = 1\nlocal v1 = `value={v0}`\ntype T = typeof(v1)\nprint(v1)\n"
	local analysis = analyze(source)
	assert(analysis.bindingCount == 2)
	assert(analysis.bindings[1].referenceCount == 1)
	assert(analysis.bindings[2].referenceCount == 2)
	local result = Rename.rename(source, { l1 = "amount", l2 = "message" })
	assert(result.ok, result.error)
	assert(
		result.source == "local amount = 1\nlocal message = `value={amount}`\ntype T = typeof(message)\nprint(message)\n",
		result.source
	)
end)

test("partial renames, no-ops, private table fields, and unknown ids", function()
	local source = "local v0 = {}\nlocal v1 = 2\nfunction v0:method() return v1 end\nprint(v0.method)\n"
	local analysis = analyze(source)
	local first = bindingNamed(analysis, "v0")
	local second = bindingNamed(analysis, "v1")

	local partial = Rename.rename(source, { [first.id] = "object" })
	assert(partial.ok, partial.error)
	assert(partial.source == "local object = {}\nlocal v1 = 2\nfunction object:method() return v1 end\nprint(object.method)\n", partial.source)
	assert(#partial.plan.changes == 1)

	local unchanged = Rename.rename(source, { [first.id] = "v0" })
	assert(unchanged.ok, unchanged.error)
	assert(unchanged.source == source)
	assert(#unchanged.plan.changes == 0)
	assert(#unchanged.plan.edits == 0)

	local unknown = Rename.rename(source, { l999 = "object" })
	assert(not unknown.ok and unknown.stage == "plan")
	assert(unknown.source == source)
end)

test("a rename that does not change the graph still works with reused local names", function()
	local source = "local v0 = 1\nprint(v0)\nlocal v1 = 2\nprint(v1)\n"
	local result = Rename.rename(source, { l1 = "reused", l2 = "reused" })
	assert(result.ok, result.error)
	assert(result.source == "local reused = 1\nprint(reused)\nlocal reused = 2\nprint(reused)\n", result.source)
end)

test("Rename.apply reuses an existing analysis without another initial parse", function()
	local source = "local v0 = 1\nprint(v0)\n"
	local analysis = analyze(source)
	local result = Rename.apply(source, analysis, { l1 = "value" })
	assert(result.ok, result.error)
	assert(result.source == "local value = 1\nprint(value)\n", result.source)
	assert(result.analysis == analysis)
end)

print(string.format("\n%d passed, %d failed", passed, failed))
if failed > 0 then
	error(string.format("%d binding/rename test(s) failed", failed))
end
