% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_generate_irs
% MEX interface test for quadriga_lib.generate_irs.
% Scope: each input position, omitted and [] inputs, row and column positions, error paths.
% Physics validation lives in the Catch2 suite (test_generate_antenna.cpp, test_get_channels_irs.cpp).

%% Directions, defaults and gain
a = quadriga_lib.generate_irs( [], [], [], [2, 2], [], [], [], [], [], [], -20, [0, 0], [0, 0] );
assertEqual( size(a.e_theta), [37, 73, 4] );           % res = 5
assertEqual( a.center_freq, 299792458 );
assertTrue( strcmp(a.name, 'irs') );
assertElementsAlmostEqual( a.port_weights, 0.1 * ones(4, 1), 'absolute', 1e-12 );

% Pan 30 degree, d_H = 0.5: phase step -pi/2 toward +y; the Tx row serves both entries
a = quadriga_lib.generate_irs( 30, 3e9, [], [1, 2], [], [], [], [], [], [], [], [0, 30], [0, 0; 0, 30] );
s = sqrt(0.5);
assertElementsAlmostEqual( a.port_weights, [s + 1i*s, 1i; s - 1i*s, -1i], 'absolute', 1e-12 );

%% Positions far away equal directions, also mixed, for a moved and turned IRS
ip = [1; 2; 3];
io = [0; 0; 0.5];
p1 = ip + 1e8 * [cos(pi/6 + 0.5); sin(pi/6 + 0.5); 0];
p0 = ip + 1e8 * [cos(0.5); sin(0.5); 0];
b = quadriga_lib.generate_irs( 30, 3e9, [], [1, 2], [], [], p1, [p0, p1], ip, io );
assertElementsAlmostEqual( b.port_weights, a.port_weights, 'absolute', 1e-6 );
b = quadriga_lib.generate_irs( 30, 3e9, [], [1, 2], [], [], p1', [], ip', io', [], [], [0, 0; 0, 30] );
assertElementsAlmostEqual( b.port_weights, a.port_weights, 'absolute', 1e-6 );

%% element, spacing and pol
a = quadriga_lib.generate_irs( 30, 3e9, [60, 60], [1, 2], 0.4, [3, 1], [], [], [], [], [], 0, 0 );
b = quadriga_lib.generate_antenna( '3gpp', 30, 3e9, [], [1, 2], 0.4, [3, 1] );
assertEqual( size(a.port_weights), [4, 1] );
assertElementsAlmostEqual( a.element_pos, b.element_pos, 'absolute', 1e-12 );

%% Errors
assert_throws( @() quadriga_lib.generate_irs(), 'Exactly one of the inputs ''tx_pos'' and ''steer_tx'' must be given.' );
args = cell(1, 14);
assert_throws( @() quadriga_lib.generate_irs( args{:} ), 'Wrong number of input arguments.' );
assert_throws( @() out2( args{1:13} ), 'Wrong number of output arguments.' );

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.generate_irs( varargin{:} ); %#ok<ASGLU>
end

% Assert that fn() raises an error whose message contains expected (substring).
function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end
