% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_thread_count
% MEX interface test for quadriga_lib.thread_count.
% The rule of the automatic mode is tested in the Catch2 suite (test_thread_count.cpp).

n_auto = quadriga_lib.thread_count(0);
assertTrue(isa(n_auto, 'double') && isscalar(n_auto) && n_auto >= 1);
assertEqual(quadriga_lib.thread_count(), n_auto);

assertEqual(quadriga_lib.thread_count(3), 3);
assertEqual(quadriga_lib.thread_count(), 3);
assertEqual(quadriga_lib.thread_count([]), 3);
assertEqual(quadriga_lib.thread_count(uint32(2)), 2);
assertEqual(quadriga_lib.thread_count(single(1)), 1);

assertEqual(quadriga_lib.thread_count(0), n_auto);

% Errors leave the setting unchanged
msg = { 'Wrong number of input arguments.', 'Wrong number of output arguments.', ...
    '''n_threads'' must be a single value.', '''n_threads'' must be at most 1024.' };
for i = 1 : 4
    try
        switch i
            case 1
                quadriga_lib.thread_count(1, 2);
            case 2
                [~, ~] = quadriga_lib.thread_count();
            case 3
                quadriga_lib.thread_count([1, 2]);
            case 4
                quadriga_lib.thread_count(1025);
        end
        error('moxunit:exceptionNotRaised', 'Expected an error!');
    catch ME
        if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, msg{i}))
            error('moxunit:exceptionNotRaised', ['EXPECTED: "', msg{i}, '", GOT: "', ME.message, '"']);
        end
    end
end
try
    quadriga_lib.thread_count(-1);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    assertFalse(strcmp(ME.identifier, 'moxunit:exceptionNotRaised'));
end
assertEqual(quadriga_lib.thread_count(), n_auto);

end
