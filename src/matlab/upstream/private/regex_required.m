function text = regex_required(text,pattern,replacement,expected)
if nargin < 4, expected = 1; end
assert(numel(regexp(text,pattern,'start'))==expected,'Unexpected upstream match count for %s',pattern);
text = regexprep(text,pattern,replacement);
end
