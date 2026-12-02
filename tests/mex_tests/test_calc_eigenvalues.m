% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_calc_eigenvalues
% MEX interface test for quadriga_lib.calc_eigenvalues.
% Scope: argument and output handling, sizes, defaults, error paths.
% The eigenvalues themselves are tested in the Catch2 suite (test_calc_eigenvalues.cpp).

%% Setup: 2 Rx, 3 Tx, 24 subcarriers, 2 snapshots
% Row 1 uses only column 1 and row 2 only column 3, so the mean powers of the two entries are the eigenvalues of both
% sides (and 0 for the third Tx value)
k = 0:23;
power = cat( 3, [ 1 + k; 50 + 2 * k ], [ 100 + k; 3 * k ] );                    % [ entry, k, snapshot ]
hmat = complex( zeros(2, 3, 24, 2) );
for s = 1:2
    hmat(1, 1, :, s) = sqrt( power(1, :, s) ) .* exp( 1j * k );
    hmat(2, 3, :, s) = -1j * sqrt( power(2, :, s) );
end
hmat_in = hmat + 0;
ref_12 = zeros(2, 2, 2);                                                        % [ n_eig, n_group, n_snap ]
for s = 1:2
    ref_12(:, :, s) = sort( [ mean( power(:, 1:12, s), 2 ), mean( power(:, 13:24, s), 2 ) ], 1, 'descend' );
end

%% Basic call, defaults as omitted and []
ev = quadriga_lib.calc_eigenvalues( hmat );
assertEqual( size(ev), [2, 2, 2] );
assertTrue( isa(ev, 'double') && isreal(ev) );
assertElementsAlmostEqual( ev, ref_12, 'absolute', 1e-10 );
assertEqual( hmat, hmat_in );
assertEqual( quadriga_lib.calc_eigenvalues( hmat, [], [] ), ev );
assertEqual( quadriga_lib.calc_eigenvalues( hmat, 12, false ), ev );

%% Options
ev_tx = quadriga_lib.calc_eigenvalues( hmat, [], true );
assertElementsAlmostEqual( ev_tx, cat( 1, ref_12, zeros(1, 2, 2) ), 'absolute', 1e-10 );
ev_0 = quadriga_lib.calc_eigenvalues( hmat, 0 );
assertEqual( size(ev_0), [2, 1, 2] );
assertElementsAlmostEqual( ev_0, sort( mean( power, 2 ), 1, 'descend' ), 'absolute', 1e-10 );
assertElementsAlmostEqual( quadriga_lib.calc_eigenvalues( hmat, 1 ), sort( power, 1, 'descend' ), 'absolute', 1e-10 );

%% Sizes: missing trailing input dimensions are 1, trailing output dimensions of 1 are dropped
ev_3d = quadriga_lib.calc_eigenvalues( hmat(:, :, :, 2) );
assertEqual( size(ev_3d), [2, 2] );
assertElementsAlmostEqual( ev_3d, ref_12(:, :, 2), 'absolute', 1e-10 );
assertElementsAlmostEqual( quadriga_lib.calc_eigenvalues( [ 3, 4j; 0, 0 ], 1 ), [25; 0], 'absolute', 1e-12 );
assertElementsAlmostEqual( quadriga_lib.calc_eigenvalues( [ 3; 4j ], 1 ), [25; 0], 'absolute', 1e-12 );
assertElementsAlmostEqual( quadriga_lib.calc_eigenvalues( [ 3; 4j ], 0, true ), 25, 'absolute', 1e-12 );

%% Outputs: none
quadriga_lib.calc_eigenvalues( hmat );
assertEqual( ans, ev ); %#ok<NOANS>

%% Types: real and single input, options of other classes
assertElementsAlmostEqual( quadriga_lib.calc_eigenvalues( abs(hmat) ), ref_12, 'absolute', 1e-10 );
ev_s = quadriga_lib.calc_eigenvalues( single(hmat), int32(12), 1 );
assertTrue( isa(ev_s, 'double') );
assertElementsAlmostEqual( ev_s, ev_tx, 'absolute', 1e-4 );

%% Errors
assert_throws( @() quadriga_lib.calc_eigenvalues(), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.calc_eigenvalues( hmat, 12, false, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out2( hmat ), 'Wrong number of output arguments.' );
for group_size = { -1, 1.5, NaN, Inf }
    assert_throws( @() quadriga_lib.calc_eigenvalues( hmat, group_size{1} ), ...
        'Input ''group_size'' must be a non-negative integer.' );
end
assert_throws( @() quadriga_lib.calc_eigenvalues( hmat, 5 ), ...
    'Input ''group_size'' must divide the number of subcarriers in ''hmat''.' );                    % C++
assert_throws( @() quadriga_lib.calc_eigenvalues( [] ), 'Input ''hmat'' cannot be empty.' );        % C++

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.calc_eigenvalues( varargin{:} ); %#ok<ASGLU>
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
