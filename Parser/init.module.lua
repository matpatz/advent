local Raw = require("./Raw.module")

local Parser = {}

Parser.Syntax = Raw.Syntax
Parser.Confusables = Raw.Confusables

-- Returns the raw CST-backed tree the converter understands, or raises with the
-- parser's own diagnostics. `StoreCstData = false` trades literal spellings and
-- comment positions for parse speed; only generated code takes that trade.
function Parser.Parse(Source: string, Options: { [string]: any }?): { [string]: any }
	assert(type(Source) == "string", "Source must be a string")

	local ParseOptions = {
		storeCstData = Options == nil or Options.StoreCstData ~= false,
	}

	local Ok, Result = Raw.parse(Source, ParseOptions)

	if not Ok then
		local Messages = {}
		for _, ParseError in Result.errors or {} do
			Messages[#Messages + 1] = ParseError.message
		end
		error("Parser.Parse failed:\n" .. table.concat(Messages, "\n"), 0)
	end

	return Result
end

return Parser
