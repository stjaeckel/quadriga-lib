% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_blocker_loss
% MEX interface test for quadriga_lib.blocker_loss and the blockage inputs of the layout functions.
% Scope: argument and output handling, the links fields, the flags of get_channels_tr38901, error paths.
% Physics validation lives in the Catch2 suite (test_blocker_loss.cpp, test_init_link_states.cpp).

d = pi / 180;
blk = [ 30 * d; 0; 10 * d; 5 * d; 10 ];      % azimuth, elevation, width, height, distance

%% Values at the center of a region (TR 38.901 eq. (7.6-22), all signs +) and outside
lam = 299792458 ./ [ 3.5e9, 28e9 ];
F = @( a, l ) atan( pi / 2 * sqrt( pi ./ l * 10 * ( 1 / cos( a ) - 1 ) ) ) / pi;
ref = -20 * log10( 1 - 4 * F( 5 * d, lam ) .* F( 2.5 * d, lam ) );
L = quadriga_lib.blocker_loss( [ 3.5e9; 28e9 ], [ 30 * d; 200 * d ], [ 0; 0 ], blk );
assertEqual( size( L ), [ 2, 2 ] );
assertElementsAlmostEqual( L(1, :), ref, 'relative', 1e-10 );
assertEqual( L(2, :), [ 0, 0 ] );
assertEqual( quadriga_lib.blocker_loss( 28e9, 30 * d, 0, blk' ), L(1, 2) );          % one blocker as a row
assertEqual( quadriga_lib.blocker_loss( 28e9, 30 * d, 0, zeros( 5, 0 ) ), 0 );

%% Self-blocking turned by the heading; source distance
land = [ 40; -20; 160; 75 ] * d;
assertEqual( quadriga_lib.blocker_loss( 28e9, 1 + 40 * d, -20 * d, zeros( 5, 0 ), land, 1 ), 30 );
assertEqual( quadriga_lib.blocker_loss( 28e9, 1 + 40 * d, -20 * d, zeros( 5, 0 ), land, 1 + pi ), 0 );
assertEqual( quadriga_lib.blocker_loss( 28e9, 30 * d, 0, blk, [], 0, Inf ), L(1, 2) );
assertEqual( quadriga_lib.blocker_loss( 28e9, 30 * d, 0, blk, [], 0, 5 ), 0 );

%% Errors
assert_throws( @() quadriga_lib.blocker_loss( 28e9, 0, 0 ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.blocker_loss( 28e9, 0, 0, ones( 4, 1 ) ), 'Input ''blockers'' must have 5 rows.' );
assert_throws( @() quadriga_lib.blocker_loss( 28e9, 0, 0, blk, [ 1, 2 ] ), 'Input ''self_region'' must be empty or have 4 finite entries.' );

%% Layout: links fields, grip flag of get_channels_tr38901
bs = quadriga_lib.generate_antenna( '3gpp', 10, 7e9, [], [ 2, 1, 1, 1 ] );
hh = quadriga_lib.generate_antenna( '3GPP-UT', 10, 7e9, [], [], [], [], [], [], [], [ 1, 7, 3, 5 ] );
[ ~, g0, L0 ] = quadriga_lib.get_channels_tr38901( bs, hh, 'UMi', 7e9, 3, 4, [], 0, [], [], [], [], [], '', { 'grip', 'rsrp' } );
[ ~, g1, L1 ] = quadriga_lib.get_channels_tr38901( bs, hh, 'UMi', 7e9, 3, 4, [], 0, [], [], [], [], [], '', ...
    { 'grip', 'blockage', 'selfblock', 'rsrp' } );
assertEqual( numel( L1.links.blockage ), 8 );
assertTrue( all( isnan( L1.links.blockage ) ) );
assertEqual( L1.links.selfblock, true );
assertTrue( isempty( L0.links.blockage ) );
assertTrue( all( g1(:) <= g0(:) + 1e-9 ) );
assertTrue( any( g1(:) < g0(:) - 1 ) );
L = quadriga_lib.init_link_states( L0, '38.901', 'blockage', [], [], [ 2, NaN, 20 ], '', 4 );
assertEqual( L.links.blockage([ 1, 3 ])', [ 2, 20 ] );
assertEqual( numel( quadriga_lib.get_channels_layout( L ) ), 27 );    % 9 UTs, the 3 sectors of the serving site
Ls = quadriga_lib.init_link_states( L0, '38.901', 'selfblock', [], [], [], '', 4 );     % selfblock reaches the channels through the struct
Lo = Ls;
Lo.links.selfblock = false;
c_on = quadriga_lib.get_channels_layout( Ls, 'rays' );          % paths: taps could gain from a partly blocked sum
c_off = quadriga_lib.get_channels_layout( Lo, 'rays' );
p_on = arrayfun( @( c ) sum( abs( c.coeff(:) ).^2 ), c_on );
p_off = arrayfun( @( c ) sum( abs( c.coeff(:) ).^2 ), c_off );
assertTrue( all( p_on(:) <= p_off(:) * ( 1 + 1e-9 ) ) );
assertTrue( any( p_on(:) < 0.8 * p_off(:) ) );
assert_throws( @() quadriga_lib.init_link_states( L0, '38.901', [], [], [], 2 ), 'Input ''blockage'' needs the flag ''blockage''.' );
assert_throws( @() quadriga_lib.get_channels_tr38901( bs, bs, 'UMi', 7e9, 1, 4, [], 0, [], [], [], [], [], '', 'grip' ), ...
    'Flag ''grip'': the UT array must be a handheld UT' );

end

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
