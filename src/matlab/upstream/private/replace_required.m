function text = replace_required(text,pattern,replacement,expected)
if nargin < 4, expected = 1; end
assert(count(text,pattern)==expected,'Unexpected upstream match count for %s',pattern);
text = strrep(text,pattern,replacement);
end
