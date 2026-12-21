% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_channel_reverse
% MEX interface test for quadriga_lib.channel_reverse.
% Scope: struct array input, one member of each kind, the round trip, error paths.
% The reversal of every member is tested in the Catch2 suite (test_channel_reverse.cpp).

%% Setup: 2 snapshots, 2 Rx and 3 Tx ports, 2 paths with 0 and 2 interaction points
c = struct();
c.name = 'BS1_UT2';
c.tx_pos = [ 1, 2; 3, 4; 5, 6 ];
c.rx_pos = [ 7; 8; 9 ];
c.coeff = complex( reshape( 1:24, 2, 3, 2, 2 ), reshape( 25:48, 2, 3, 2, 2 ) );
c.delay = reshape( (1:24) * 1e-9, 2, 3, 2, 2 );
c.path_gain = [ 1, 2; 3, 4 ];
c.polmat = reshape( 1:32, 8, 2, 2 );
c.path_angles = reshape( 1:16, 2, 4, 2 );
c.n_interact = uint32( [ 0, 0; 2, 2 ] );
c.interact_coord = reshape( 1:12, 3, 2, 2 );
c.center_freq = 3.5e9;

%% Members
r = quadriga_lib.channel_reverse( c );
assertEqual( r.name, 'UT2_BS1' );
assertEqual( r.tx_pos, c.rx_pos );
assertEqual( r.rx_pos, c.tx_pos );
assertEqual( size( r.coeff ), [ 3, 2, 2, 2 ] );
assertEqual( r.coeff, permute( c.coeff, [ 2, 1, 3, 4 ] ) );                   % no conjugation
assertEqual( r.delay, permute( c.delay, [ 2, 1, 3, 4 ] ) );
assertEqual( r.path_gain, c.path_gain );
assertEqual( r.polmat, c.polmat( [ 1, 2, 5, 6, 3, 4, 7, 8 ], :, : ) );
assertEqual( r.path_angles, c.path_angles( :, [ 3, 4, 1, 2 ], : ) );
assertEqual( r.interact_coord, c.interact_coord( :, [ 2, 1 ], : ) );

%% Twice gives the original; a struct array
b = quadriga_lib.channel_reverse( r );
assertEqual( b.name, c.name );
assertEqual( b.coeff, c.coeff );
assertEqual( b.polmat, c.polmat );
r2 = quadriga_lib.channel_reverse( [ c, c ] );
assertEqual( size( r2 ), [ 1, 2 ] );
assertEqual( r2(2).coeff, r.coeff );
r2 = quadriga_lib.channel_reverse( [ c; c ] );                                % a column keeps its shape
assertEqual( size( r2 ), [ 2, 1 ] );

%% Errors
assertExceptionThrown( @() quadriga_lib.channel_reverse(), 'quadriga_lib:CPPerror' );
assertExceptionThrown( @() quadriga_lib.channel_reverse( c, 1 ), 'quadriga_lib:CPPerror' );
try
    [ ~, ~ ] = quadriga_lib.channel_reverse( c );
    error( 'moxunit:exceptionNotRaised', 'Expected an error' );
catch err
    assertEqual( err.identifier, 'quadriga_lib:CPPerror' );
end
d = c;
d.polmat = d.polmat( 1:6, :, : );                                              % polmat must have 8 rows
assertExceptionThrown( @() quadriga_lib.channel_reverse( d ), 'quadriga_lib:CPPerror' );
try
    quadriga_lib.channel_reverse( [ c, d ] );
    error( 'moxunit:exceptionNotRaised', 'Expected an error' );
catch err
    assertEqual( err.identifier, 'quadriga_lib:CPPerror' );
    assertFalse( isempty( strfind( err.message, 'Entry 2: ' ) ) );            % the 1-based entry of the struct array
end
end
