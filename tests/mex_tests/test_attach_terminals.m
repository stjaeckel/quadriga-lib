% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_attach_terminals
% MEX interface test for quadriga_lib.attach_terminals.
% Scope: argument and output handling, 1-based node and site indices, defaults, error paths.
% The two rules, the ties and the antennas are tested in the Catch2 suite (test_attach_terminals.cpp).

%% Setup: site A (100 m from U1) with two sectors, site B (100 m from U2); UMa
fn_tx = 'test_attach_terminals_tx.csv';
fn_rx = 'test_attach_terminals_rx.csv';
cleanup = onCleanup( @() delete_files( { fn_tx, fn_rx } ) ); %#ok<NASGU>
write_text( fn_tx, [ 'name,sector,x,y,z,scenario,heading\n', ...
    'A,0,0,0,25,UMa,0\n', ...
    'A,1,,,,,180\n', ...
    'B,0,1000,0,25,UMa,0\n' ] );
write_text( fn_rx, 'name,x,y,z,indoor\nU1,100,0,1.5,0\nU2,900,0,1.5,0\n' );
L = quadriga_lib.layout_csv_read( fn_tx, fn_rx, [ 2e9, 3.5e9 ] );
L2 = quadriga_lib.init_link_states( L, '38.901', [], [], 2e9, 0, 100, '', 5 );

%% Basic call: the serving Tx node and site of each terminal, 1-based; the coupling gain of all Tx nodes
[ node, site, gain_dB ] = quadriga_lib.attach_terminals( L2 );
assertEqual( node, uint64( [ 1; 3 ] ) );                                        % a tie of the sectors of A goes to the lowest node
assertEqual( site, uint64( [ 1; 2 ] ) );
assertEqual( size( gain_dB ), [ 2, 3 ] );                                       % [n_rx_terminal, n_tx_node]
assertEqual( gain_dB(:, 1), gain_dB(:, 2) );                                    % same antenna at the same position
assertTrue( gain_dB(1, 1) > gain_dB(1, 3) && gain_dB(2, 3) > gain_dB(2, 1) );   % the nearer site has the higher gain

%% Optional inputs: rule 'rsrp' with the rays of all links, frequency and port (1-based)
rays = quadriga_lib.generate_rays( L2 );
[ node2, site2, rsrp ] = quadriga_lib.attach_terminals( L2, 'rsrp', rays );
assertEqual( node2, node );
assertEqual( site2, site );
assertEqual( size( rsrp ), [ 2, 3 ] );
assertFalse( isequal( rsrp, gain_dB ) );
[ node3, ~, gain3 ] = quadriga_lib.attach_terminals( L2, 'large_scale', {}, 2, 2 );
assertEqual( node3, node );
assertFalse( isequal( gain3, gain_dB ) );                                       % another band and port
[ node4, ~, gain4 ] = quadriga_lib.attach_terminals( L2, 'large_scale', [], 1, 1 );
assertEqual( node4, node );
assertEqual( gain4, gain_dB );                                                  % [] and the defaults
[ ~, ~, gain5 ] = quadriga_lib.attach_terminals( L2, 'rsrp', rays, 2 );
assertFalse( isequal( gain5, rsrp ) );
L3 = L2;
L3.pairing = [ 2; 1 ];                                                          % pairing is ignored
assertEqual( quadriga_lib.attach_terminals( L3 ), node );
assertEqual( L2.pairing, zeros( 0, 0, 'uint64' ) );

%% oxygen (input 6): no loss at 3.5 GHz, 15 dB/km over the LOS distance at 60 GHz (large scale); off by default
Lo = quadriga_lib.init_link_states( setfield( L, 'center_freq', [ 3.5e9; 60e9 ] ), '38.901', [], [], 2e9, 0, 100, '', 5 ); %#ok<SFLD>
rays_o = quadriga_lib.generate_rays( Lo );
d = sqrt( [ 100, 100, 900; 900, 900, 100 ].^2 + 23.5^2 );
alpha = [ 0, 15 ];
for i_freq = 1 : 2
    [ ~, ~, off ] = quadriga_lib.attach_terminals( Lo, 'large_scale', {}, i_freq );
    [ ~, ~, on ] = quadriga_lib.attach_terminals( Lo, 'large_scale', {}, i_freq, 1, 'oxygen' );
    assertElementsAlmostEqual( on - off, -alpha( i_freq ) * d / 1000, 'absolute', 1e-10 );
    [ ~, ~, off2 ] = quadriga_lib.attach_terminals( Lo, 'large_scale', {}, i_freq, 1 );
    assertElementsAlmostEqual( off2, off, 'absolute', 1e-10 );
    [ ~, ~, off ] = quadriga_lib.attach_terminals( Lo, 'rsrp', rays_o, i_freq );
    [ ~, ~, on ] = quadriga_lib.attach_terminals( Lo, 'rsrp', rays_o, i_freq, [], 'oxygen' );
    assertTrue( all( abs( on(:) - off(:) ) < 1e-10 ) == ( i_freq == 1 ) );
end
assertTrue( all( off(:) - on(:) > 15 * d(:) / 1000 - 1e-10 ) );                  % no path is shorter than the LOS distance

%% 'rsrp' without rays ({}, [] or not given): generated, the values of the call with the rays of generate_rays
for i_freq = 1 : 2                                                              % 3.5 GHz without, 60 GHz with oxygen
    oxygen = {};
    if i_freq == 2
        oxygen = 'oxygen';
    end
    [ n0, s0, g0 ] = quadriga_lib.attach_terminals( Lo, 'rsrp', rays_o, i_freq, 1, oxygen );
    for e = { {}, [] }
        [ n1, s1, g1 ] = quadriga_lib.attach_terminals( Lo, 'rsrp', e{1}, i_freq, 1, oxygen );
        assertEqual( n1, n0 );
        assertEqual( s1, s0 );
        assertElementsAlmostEqual( g1, g0, 'absolute', 1e-10 );
    end
end
[ ~, ~, g1 ] = quadriga_lib.attach_terminals( L2, 'rsrp' );
assertElementsAlmostEqual( g1, rsrp, 'absolute', 1e-10 );
write_text( fn_tx, 'name,x,y,z,scenario\nA,0,0,25,UMa\n' );                   % a terminal at the only site: no link
write_text( fn_rx, 'name,x,y,z,indoor\nU1,0,0,25,0\n' );
Le = quadriga_lib.init_link_states( quadriga_lib.layout_csv_read( fn_tx, fn_rx, 3.5e9 ), '38.901', [], [], 2e9, 0, 100, '', 5 );
[ ne, se, ge ] = quadriga_lib.attach_terminals( Le, 'rsrp' );
assertEqual( ne, uint64( 1 ) );                                                 % node 1, gain -Inf
assertEqual( se, uint64( 1 ) );
assertEqual( ge, -Inf );

%% Unknown fields in the nested rays
rays_x = rays;
rays_x{1}(1).foo = 1;
assert_throws( @() quadriga_lib.attach_terminals( L2, 'rsrp', rays_x ), 'Unknown field ''foo'' in ''rays{1}''.' );
rays_x{1}(1).strict = false;
[ ~, ~, rsrp_x ] = quadriga_lib.attach_terminals( L2, 'rsrp', rays_x );
assertElementsAlmostEqual( rsrp_x, rsrp, 'absolute', 1e-10 );

%% Outputs: none and fewer
quadriga_lib.attach_terminals( L2 );
assertEqual( ans, node );
[ node6, site6 ] = quadriga_lib.attach_terminals( L2 );
assertEqual( node6, node );
assertEqual( site6, site );

%% Type handling: int8 frequency and port
assertEqual( quadriga_lib.attach_terminals( L2, 'large_scale', {}, int8( 2 ), uint8( 2 ) ), node );

%% Errors
assert_throws( @() quadriga_lib.attach_terminals(), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.attach_terminals( L2, 'rsrp', rays, 1, 1, 'oxygen', 1 ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.attach_terminals( L2, 'rsrp', rays, 1, 1, true ), 'Input ''flags'' must be a char array, a string or a cell array of strings.' );
assert_throws( @() quadriga_lib.attach_terminals( L2, 'rsrp', rays, 1, 1, 'y' ), 'Input ''flags'' has the unknown flag ''y''; allowed: ''oxygen''.' );   % C++
assert_throws( @() out4( L2 ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.attach_terminals( 1 ), 'Input ''layout'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.attach_terminals( L2, 'large_scale', 5 ), 'Input ''rays'' must be a cell array of struct arrays.' );
assert_throws( @() quadriga_lib.attach_terminals( L2, 'large_scale', {}, 0 ), 'Input ''i_freq'' cannot be 0 (1-based index).' );
assert_throws( @() quadriga_lib.attach_terminals( L2, 'large_scale', {}, 1, 0 ), 'Input ''i_tx_port'' cannot be 0 (1-based index).' );
assert_throws( @() quadriga_lib.attach_terminals( L2, 'large_scale', {}, 3 ), 'Input ''i_freq'' must select one of the 2 frequencies of the layout.' );   % C++
assert_throws( @() quadriga_lib.attach_terminals( L2, 'large_scale', {}, 1, 3 ), 'Input ''i_tx_port'' must select one of the 2 ports' );                        % C++
assert_throws( @() quadriga_lib.attach_terminals( L2, 'foo' ), 'Input ''rule'' must be ''large_scale'' or ''rsrp''.' );                                                 % C++
assert_throws( @() quadriga_lib.attach_terminals( L2, 'rsrp', rays(1:end-1) ), 'Input ''rays'' must be empty or hold the rays of all links' );                         % C++

end

% Request 4 outputs so that the output-count guard fires
function out4(varargin)
[~, ~, ~, ~] = quadriga_lib.attach_terminals( varargin{:} ); %#ok<ASGLU>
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

% Write a text file; escapes such as \n in the text are converted by fprintf (the texts hold no percent signs)
function write_text(fn, text)
fid = fopen(fn, 'w');
fprintf(fid, text);
fclose(fid);
end

% Delete the files that exist
function delete_files(files)
for n = 1 : numel(files)
    if exist(files{n}, 'file')
        delete(files{n});
    end
end
end
