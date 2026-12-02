% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_set_grip
% MEX interface test for quadriga_lib.set_grip.
% Scope: argument and output handling, 1-based node indices, defaults, error paths.
% The shares, the antennas and the orientations are tested in the Catch2 suite (test_set_grip.cpp).

L = quadriga_lib.generate_layout( '38.901_UMi', 1, 7e9, [], [], [], [], [], [], [], true, 1 );
n = numel( L.rx.name );

%% Basic call: all terminals, TR shares, given seed
[ L2, grip ] = quadriga_lib.set_grip( L, struct( 'res', 45, 'locations', [ 1 7 3 5 ] ), [], [], true, 3 );
assertEqual( size( grip ), [ n, 1 ] );
assertTrue( all( grip <= 3 ) );
tilt = [ 45 45 0 90 ]; bank = [ 0 0 45 0 ];
assertElementsAlmostEqual( L2.rx.orientation(2, :), deg2rad( tilt( double( grip' ) + 1 ) ), 'absolute', 1e-14 );
assertElementsAlmostEqual( L2.rx.orientation(1, :), deg2rad( bank( double( grip' ) + 1 ) ), 'absolute', 1e-14 );
assertEqual( L2.rx.orientation(3, :), L.rx.orientation(3, :) );                  % heading kept
assertTrue( all( L2.rx.i_antenna > 0 ) );
[ ~, again ] = quadriga_lib.set_grip( L, struct( 'res', 45, 'locations', [ 1 7 3 5 ] ), [], [], true, 3 );
assertEqual( again, grip );
[ ~, other ] = quadriga_lib.set_grip( L, struct( 'res', 45, 'locations', [ 1 7 3 5 ] ), [], [], true, 4 );
assertTrue( any( other ~= grip ) );                                                % the seed is used

%% Optional inputs: 1-based nodes, weights, no orientation
[ L3, g3 ] = quadriga_lib.set_grip( L, struct( 'res', 45 ), [ 1 3 ], [ 0 0 1 0 ], false, 1 );
assertEqual( find( g3 )', [ 1 3 ] );
assertEqual( double( g3( [ 1 3 ] ) )', [ 2 2 ] );
assertEqual( L3.rx.orientation, L.rx.orientation );
[ L4, g4 ] = quadriga_lib.set_grip( L );                                            % defaults: TR shares, layout seed
[ L5, g5 ] = quadriga_lib.set_grip( L, [], [], [ 0.1 0.522 0.261 0.117 ], true, L.seed );
assertEqual( g4, g5 );
assertEqual( L4.rx.orientation, L5.rx.orientation );
assertTrue( any( L4.rx.orientation(:) ~= L.rx.orientation(:) ) );
L6 = quadriga_lib.set_grip( L );                                                    % one output
assertEqual( numel( L6.rx.i_antenna ), n );

%% Errors
assert_throws( @() quadriga_lib.set_grip( L, struct( 'grip', 1 ) ), 'must not hold ''grip''' );
assert_throws( @() quadriga_lib.set_grip( L, struct( 'center_freq', 7e9 ) ), 'must not hold ''center_freq''' );
assert_throws( @() quadriga_lib.set_grip( L, struct( 'res', 45 ), [], [ 1 2 ] ), 'Input ''share'' must have 4 entries' );
assert_throws( @() quadriga_lib.set_grip( L, struct( 'res', 45 ), 1000 ), 'Input ''i_node'' has an index outside the nodes of the Rx side' );
assert_throws( @() quadriga_lib.set_grip( L, [], [], [], true, 1, 2 ), 'Wrong number of input arguments' );
assert_throws( @() quadriga_lib.set_grip(), 'Wrong number of input arguments' );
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
